#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/resource.h>

#include "core/metrics.hpp"
#include "inference/model_metadata.hpp"
#include "inference/onnx_classifier.hpp"
#include "vision/image_preprocessor.hpp"

namespace {

struct Options {
    std::string model;
    std::string image;
    std::string manifest;
    std::string output;
    int threads = 2;
    int limit = 0;
    bool help = false;
};

struct Timing {
    double readMs = 0.0;
    double preprocessMs = 0.0;
    double inferenceMs = 0.0;
    double totalMs = 0.0;
};

struct ImageRun {
    maizvision::Prediction prediction;
    Timing timing;
};

struct ManifestRow {
    std::string imagePath;
    int trueId = -1;
    std::string trueClass;
};

void printUsage() {
    std::cout << "Uso:\n"
              << "  maizvision_inference_openmp --model MODEL.onnx --image IMAGE --threads N\n"
              << "  maizvision_inference_openmp --model MODEL.onnx --manifest CSV --output CSV --threads N\n"
              << "Opciones:\n"
              << "  --threads N   Hilos OpenMP (default 2); ONNX Runtime usa 1 hilo interno\n"
              << "  --limit N     Limitar el numero de imagenes del manifiesto\n";
}

Options parseArguments(int argc, char** argv) {
    Options options;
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
        } else if (argument == "--image") {
            options.image = value(argument);
        } else if (argument == "--manifest") {
            options.manifest = value(argument);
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
    if (options.image.empty() == options.manifest.empty()) {
        throw std::invalid_argument("Use exactamente uno de --image o --manifest");
    }
    if (options.threads <= 0) {
        throw std::invalid_argument("--threads debe ser positivo");
    }
    if (options.limit < 0) {
        throw std::invalid_argument("--limit no puede ser negativo");
    }
    return options;
}

double elapsedMilliseconds(const std::chrono::steady_clock::time_point& start,
                           const std::chrono::steady_clock::time_point& end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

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

void printPrediction(const std::string& path, const ImageRun& run) {
    std::cout << "image_path=" << path << "\n"
              << "class_id=" << run.prediction.classId << "\n"
              << "class_name=" << run.prediction.className << "\n"
              << "confidence=" << std::setprecision(17) << run.prediction.confidence << "\n";
    for (int index = 0; index < maizvision::kModelNumClasses; ++index) {
        std::cout << "prob_" << maizvision::kModelClassNames[static_cast<std::size_t>(index)]
                  << "=" << run.prediction.probabilities[static_cast<std::size_t>(index)] << "\n";
    }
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

void printBenchmark(const Timing& aggregate, double wallMs, int imageCount, int threads) {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "threads=" << threads << "\n"
              << "onnx_intra_threads=1\n"
              << "parallel_region_ms=" << wallMs << "\n"
              << "aggregate_read_ms=" << aggregate.readMs << "\n"
              << "aggregate_preprocess_ms=" << aggregate.preprocessMs << "\n"
              << "aggregate_inference_ms=" << aggregate.inferenceMs << "\n"
              << "mean_image_ms=" << (imageCount > 0 ? wallMs / imageCount : 0.0) << "\n";
    if (imageCount > 0 && wallMs > 0.0) {
        std::cout << "images_per_second="
                  << static_cast<double>(imageCount) / (wallMs / 1000.0) << "\n";
    }
    std::cout.unsetf(std::ios::fixed);
    std::cout << std::setprecision(6);
}

std::uint64_t readUint64File(const std::string& path) {
    std::ifstream input(path);
    std::uint64_t value = 0;
    if (input >> value) {
        return value;
    }
    return 0;
}

long maximumResidentSetKb() {
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0;
    }
    return usage.ru_maxrss;
}

void printMemory() {
    std::cout << "max_rss_kb=" << maximumResidentSetKb() << "\n";
    const std::uint64_t cgroupPeak = readUint64File("/sys/fs/cgroup/memory.peak");
    if (cgroupPeak > 0) {
        std::cout << "cgroup_memory_peak_bytes=" << cgroupPeak << "\n";
    }
}

}

int main(int argc, char** argv) {
    try {
        const Options options = parseArguments(argc, argv);
        if (options.help) {
            printUsage();
            return 0;
        }

        const auto modelStart = std::chrono::steady_clock::now();
        std::vector<std::string> classNames(maizvision::kModelClassNames.begin(), maizvision::kModelClassNames.end());
    maizvision::OnnxClassifier classifier(options.model, 1, maizvision::kModelNumClasses, classNames);
        const auto modelEnd = std::chrono::steady_clock::now();
        const double modelLoadMs = elapsedMilliseconds(modelStart, modelEnd);

        if (!options.image.empty()) {
            const ImageRun run = runImage(options.image, classifier);
            printPrediction(options.image, run);
            std::cout << "model_load_ms=" << std::fixed << std::setprecision(3) << modelLoadMs
                      << "\n";
            std::cout.unsetf(std::ios::fixed);
            std::cout << std::setprecision(6);
            printBenchmark(run.timing, run.timing.totalMs, 1, 1);
            printMemory();
            return 0;
        }

        const std::vector<ManifestRow> rows = readManifest(options.manifest);
        if (rows.empty()) {
            throw std::runtime_error("El manifiesto no contiene imagenes");
        }

        const int count = options.limit > 0
                              ? std::min(options.limit, static_cast<int>(rows.size()))
                              : static_cast<int>(rows.size());
        std::vector<ImageRun> results(static_cast<std::size_t>(count));
        std::vector<std::string> errors(static_cast<std::size_t>(count));

        const auto parallelStart = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static) num_threads(options.threads)
        for (int index = 0; index < count; ++index) {
            try {
                results[static_cast<std::size_t>(index)] =
                    runImage(rows[static_cast<std::size_t>(index)].imagePath, classifier);
            } catch (const std::exception& error) {
                errors[static_cast<std::size_t>(index)] = error.what();
            }
        }
        const auto parallelEnd = std::chrono::steady_clock::now();
        const double wallMs = elapsedMilliseconds(parallelStart, parallelEnd);

        for (const std::string& error : errors) {
            if (!error.empty()) {
                throw std::runtime_error(error);
            }
        }

        std::ofstream outputFile;
        std::ostream* output = &std::cout;
        if (!options.output.empty()) {
            outputFile.open(options.output);
            if (!outputFile) {
                throw std::runtime_error("No se pudo abrir la salida: " + options.output);
            }
            output = &outputFile;
        }

        writeCsvHeader(*output);
        Timing aggregate;
        std::vector<int> predictions;
        std::vector<int> truths;
        for (int index = 0; index < count; ++index) {
            const ManifestRow& row = rows[static_cast<std::size_t>(index)];
            const ImageRun& run = results[static_cast<std::size_t>(index)];
            writeCsvRow(*output, row, run);
            aggregate.readMs += run.timing.readMs;
            aggregate.preprocessMs += run.timing.preprocessMs;
            aggregate.inferenceMs += run.timing.inferenceMs;
            aggregate.totalMs += run.timing.totalMs;
            if (row.trueId >= 0) {
                predictions.push_back(run.prediction.classId);
                truths.push_back(row.trueId);
            }
        }
        outputFile.close();

        std::cout << "images=" << count << "\n"
                  << "model_load_ms=" << std::fixed << std::setprecision(3) << modelLoadMs
                  << "\n";
        std::cout.unsetf(std::ios::fixed);
        std::cout << std::setprecision(6);
        printBenchmark(aggregate, wallMs, count, options.threads);

        if (!predictions.empty()) {
            const maizvision::ClassificationMetrics metrics =
                maizvision::evaluatePredictions(predictions, truths);
            double macroF1 = 0.0;
            for (const double f1 : metrics.f1Score) {
                macroF1 += f1;
            }
            if (!metrics.f1Score.empty()) {
                macroF1 /= static_cast<double>(metrics.f1Score.size());
            }
            std::cout << "evaluated=" << metrics.total << "\n"
                      << "correct=" << metrics.correct << "\n"
                      << "accuracy=" << std::setprecision(6) << metrics.accuracy << "\n"
                      << "macro_f1=" << macroF1 << "\n";
        }

        printMemory();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}
