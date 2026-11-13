#include "inference/distributed_common.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include <sys/resource.h>

#include "inference/model_metadata.hpp"

namespace maizvision::distributed {

namespace {

std::string stripCarriageReturn(const std::string& line) {
    if (!line.empty() && line.back() == '\r') {
        return line.substr(0, line.size() - 1);
    }
    return line;
}

std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool quoted = false;
    for (const char character : line) {
        if (character == '"') {
            quoted = !quoted;
        } else if (character == ',' && !quoted) {
            fields.push_back(field);
            field.clear();
        } else {
            field.push_back(character);
        }
    }
    fields.push_back(field);
    return fields;
}

double elapsedMilliseconds(const std::chrono::steady_clock::time_point& start,
                           const std::chrono::steady_clock::time_point& end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

}

Options parseOptions(int argc, char** argv, bool hybrid) {
    Options options;
    options.threads = hybrid ? 2 : 1;

    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        auto value = [&](const std::string& name) {
            if (index + 1 >= argc) {
                throw std::invalid_argument("Falta el valor para " + name);
            }
            return std::string(argv[++index]);
        };

        if (argument == "--model") {
            options.model = value(argument);
        } else if (argument == "--manifest") {
            options.manifest = value(argument);
        } else if (argument == "--image-root") {
            options.imageRoot = value(argument);
        } else if (argument == "--output") {
            options.output = value(argument);
        } else if (argument == "--threads") {
            options.threads = std::stoi(value(argument));
        } else if (argument == "--limit") {
            options.limit = std::stoi(value(argument));
        } else if (argument == "--help" || argument == "-h") {
            options.help = true;
        } else {
            throw std::invalid_argument("Argumento desconocido: " + argument);
        }
    }

    if (options.help) {
        return options;
    }
    if (options.model.empty()) {
        throw std::invalid_argument("--model es obligatorio");
    }
    if (options.manifest.empty()) {
        throw std::invalid_argument("--manifest es obligatorio");
    }
    if (options.threads <= 0) {
        throw std::invalid_argument("--threads debe ser positivo");
    }
    if (options.limit < 0) {
        throw std::invalid_argument("--limit no puede ser negativo");
    }
    return options;
}

void printUsage(const std::string& program, bool hybrid) {
    std::cout << "Uso:\n"
              << "  " << program << " --model MODEL.onnx --manifest CSV [--output CSV]\n"
              << "Opciones:\n"
              << "  --image-root DIR  Prefijo para rutas relativas del manifiesto\n"
              << "  --limit N          Limitar el numero de imagenes\n";
    if (hybrid) {
        std::cout << "  --threads N        Hilos OpenMP por rank (default 2); ONNX usa 1 hilo interno\n";
    }
}

std::vector<ManifestRow> readManifest(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("No se pudo abrir el manifiesto: " + path);
    }

    std::string line;
    if (!std::getline(input, line)) {
        throw std::runtime_error("El manifiesto esta vacio: " + path);
    }

    const std::vector<std::string> header = splitCsvLine(stripCarriageReturn(line));
    int imageIndex = -1;
    int trueIdIndex = -1;
    int trueClassIndex = -1;
    for (std::size_t index = 0; index < header.size(); ++index) {
        if (header[index] == "image_path") {
            imageIndex = static_cast<int>(index);
        } else if (header[index] == "true_id") {
            trueIdIndex = static_cast<int>(index);
        } else if (header[index] == "true_class" || header[index] == "true_name") {
            trueClassIndex = static_cast<int>(index);
        }
    }
    if (imageIndex < 0) {
        throw std::runtime_error("El manifiesto no contiene la columna image_path");
    }

    std::vector<ManifestRow> rows;
    while (std::getline(input, line)) {
        line = stripCarriageReturn(line);
        if (line.empty()) {
            continue;
        }
        const std::vector<std::string> fields = splitCsvLine(line);
        if (static_cast<int>(fields.size()) <= imageIndex || fields[imageIndex].empty()) {
            continue;
        }

        ManifestRow row;
        row.imagePath = fields[imageIndex];
        if (trueIdIndex >= 0 && static_cast<int>(fields.size()) > trueIdIndex &&
            !fields[trueIdIndex].empty()) {
            row.trueId = std::stoi(fields[trueIdIndex]);
        }
        if (trueClassIndex >= 0 && static_cast<int>(fields.size()) > trueClassIndex) {
            row.trueClass = fields[trueClassIndex];
        }
        if (row.trueClass.empty() && row.trueId >= 0 && row.trueId < maizvision::kModelNumClasses) {
            row.trueClass = maizvision::kModelClassNames[static_cast<std::size_t>(row.trueId)];
        }
        rows.push_back(row);
    }
    return rows;
}

std::string resolveImagePath(const std::string& imageRoot, const std::string& imagePath) {
    if (imageRoot.empty() || imagePath.empty() || imagePath.front() == '/') {
        return imagePath;
    }
    if (imageRoot.back() == '/') {
        return imageRoot + imagePath;
    }
    return imageRoot + "/" + imagePath;
}

ImageRun runImage(const std::string& path, maizvision::OnnxClassifier& classifier) {
    ImageRun run;
    const auto readStart = std::chrono::steady_clock::now();
    const cv::Mat rgb = maizvision::loadImageRgb(path);
    const auto readEnd = std::chrono::steady_clock::now();

    const maizvision::ImageTensor tensor = maizvision::preprocessRgb(rgb);
    const auto preprocessEnd = std::chrono::steady_clock::now();

    run.prediction = classifier.predict(tensor);
    const auto inferenceEnd = std::chrono::steady_clock::now();

    run.timing.readMs = elapsedMilliseconds(readStart, readEnd);
    run.timing.preprocessMs = elapsedMilliseconds(readEnd, preprocessEnd);
    run.timing.inferenceMs = elapsedMilliseconds(preprocessEnd, inferenceEnd);
    run.timing.totalMs = run.timing.readMs + run.timing.preprocessMs + run.timing.inferenceMs;
    return run;
}

ResultRecord makeResultRecord(int index, const ImageRun& run) {
    ResultRecord record;
    record.index = index;
    record.classId = run.prediction.classId;
    record.confidence = run.prediction.confidence;
    record.probabilities = run.prediction.probabilities;
    record.readMs = run.timing.readMs;
    record.preprocessMs = run.timing.preprocessMs;
    record.inferenceMs = run.timing.inferenceMs;
    return record;
}

ImageRun makeImageRun(const ResultRecord& record) {
    ImageRun run;
    run.prediction.classId = record.classId;
    run.prediction.confidence = record.confidence;
    run.prediction.probabilities = record.probabilities;
    if (record.classId >= 0 && record.classId < maizvision::kModelNumClasses) {
        run.prediction.className =
            maizvision::kModelClassNames[static_cast<std::size_t>(record.classId)];
    }
    run.timing.readMs = record.readMs;
    run.timing.preprocessMs = record.preprocessMs;
    run.timing.inferenceMs = record.inferenceMs;
    run.timing.totalMs = record.readMs + record.preprocessMs + record.inferenceMs;
    return run;
}

void writeCsvHeader(std::ostream& output) {
    output << "image_path,class_id,class_name,confidence";
    for (const char* className : maizvision::kModelClassNames) {
        output << ",prob_" << className;
    }
    output << ",true_id,true_class,correct\n";
}

void writeCsvRow(std::ostream& output, const ManifestRow& row, const ImageRun& run) {
    output << row.imagePath << ',' << run.prediction.classId << ',' << run.prediction.className
           << ',' << std::setprecision(17) << run.prediction.confidence;
    for (const float probability : run.prediction.probabilities) {
        output << ',' << probability;
    }

    if (row.trueId >= 0) {
        output << ',' << row.trueId << ',' << row.trueClass << ','
               << (run.prediction.classId == row.trueId ? 1 : 0);
    } else {
        output << ",,,";
    }
    output << '\n';
}

std::vector<int> computeCounts(int total, int ranks) {
    if (total < 0 || ranks <= 0) {
        throw std::invalid_argument("La distribucion requiere total >= 0 y ranks > 0");
    }
    std::vector<int> counts(static_cast<std::size_t>(ranks), total / ranks);
    for (int rank = 0; rank < total % ranks; ++rank) {
        counts[static_cast<std::size_t>(rank)]++;
    }
    return counts;
}

std::vector<int> computeDisplacements(const std::vector<int>& counts) {
    std::vector<int> displacements(counts.size(), 0);
    for (std::size_t index = 1; index < counts.size(); ++index) {
        displacements[index] = displacements[index - 1] + counts[index - 1];
    }
    return displacements;
}

long maximumResidentSetKb() {
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0;
    }
    return usage.ru_maxrss;
}

unsigned long long readUint64File(const std::string& path) {
    std::ifstream input(path);
    unsigned long long value = 0;
    if (input >> value) {
        return value;
    }
    return 0;
}

}  // namespace maizvision::distributed
