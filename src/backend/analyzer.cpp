#include "backend/analyzer.hpp"

#include "inference/model_metadata.hpp"
#include "pipeline/quality_gate.hpp"

#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <atomic>

extern char** environ;

namespace maizvision::backend {

namespace {

// Las ejecuciones MPI e hibrida no pueden solaparse: varios mpirun simultaneos
// sobre el mismo hostfile compiten por los mismos nodos y por el puerto de
// coordinacion de OpenMPI.
std::mutex g_distributedMutex;
std::atomic<int> g_activeAnalyses{0};
constexpr int kMaxConcurrentAnalyses = 4;

class ActiveAnalysisGuard {
public:
    ActiveAnalysisGuard() { g_activeAnalyses.fetch_add(1); }
    ~ActiveAnalysisGuard() { g_activeAnalyses.fetch_sub(1); }
};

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

std::map<std::string, std::string> parseKeyValues(const std::string& text) {
    std::map<std::string, std::string> values;
    std::istringstream stream(text);
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line.rfind("rank=", 0) == 0) {
            continue;
        }
        const std::size_t separator = line.find('=');
        if (separator == std::string::npos) {
            continue;
        }
        const std::string key = line.substr(0, separator);
        if (values.find(key) == values.end()) {
            values.emplace(key, line.substr(separator + 1));
        }
    }
    return values;
}

double toDouble(const std::map<std::string, std::string>& values, const std::string& key) {
    const auto entry = values.find(key);
    if (entry == values.end()) {
        return 0.0;
    }
    try {
        return std::stod(entry->second);
    } catch (const std::exception&) {
        return 0.0;
    }
}

std::string toText(const std::map<std::string, std::string>& values, const std::string& key) {
    const auto entry = values.find(key);
    return entry == values.end() ? std::string() : entry->second;
}

std::string randomToken() {
    std::random_device device;
    std::mt19937_64 generator(device());
    std::ostringstream stream;
    stream << std::hex;
    for (int index = 0; index < 4; ++index) {
        stream.width(16);
        stream << std::hex << generator();
    }
    return stream.str();
}

class TemporaryFiles {
public:
    void add(const std::string& path) { paths_.push_back(path); }

    ~TemporaryFiles() {
        for (const auto& path : paths_) {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    }

private:
    std::vector<std::string> paths_;
};

bool writeFile(const std::string& path, const std::string& content) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        return false;
    }
    output.write(content.data(), static_cast<std::streamsize>(content.size()));
    return output.good();
}

bool readFile(const std::string& path, std::string& content) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        return false;
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    content = buffer.str();
    return true;
}

std::string binaryPath(const AnalyzerConfig& config, const std::string& name) {
    return (std::filesystem::path(config.binDir) / name).string();
}

void fillPrediction(const std::map<std::string, std::string>& values, AnalysisOutcome& outcome) {
    const std::string classIdText = toText(values, "class_id");
    if (!classIdText.empty()) {
        try {
            outcome.classId = std::stoi(classIdText);
        } catch (const std::exception&) {
            outcome.classId = -1;
        }
    }
    outcome.className = toText(values, "class_name");
    outcome.confidence = toDouble(values, "confidence");

    for (const auto& entry : values) {
        if (entry.first.rfind("prob_", 0) == 0) {
            try {
                outcome.probabilities.emplace_back(entry.first.substr(5),
                                                   std::stod(entry.second));
            } catch (const std::exception&) {
            }
        }
    }
}

bool fillPredictionFromCsv(const std::string& csvContent, AnalysisOutcome& outcome) {
    std::istringstream stream(csvContent);
    std::string line;
    if (!std::getline(stream, line)) {
        return false;
    }
    const std::vector<std::string> header = splitCsvLine(line);
    if (!std::getline(stream, line)) {
        return false;
    }
    const std::vector<std::string> row = splitCsvLine(line);
    if (row.size() != header.size()) {
        return false;
    }

    for (std::size_t index = 0; index < header.size(); ++index) {
        const std::string& column = header[index];
        if (column == "class_id") {
            try {
                outcome.classId = std::stoi(row[index]);
            } catch (const std::exception&) {
            }
        } else if (column == "class_name") {
            outcome.className = row[index];
        } else if (column == "confidence") {
            try {
                outcome.confidence = std::stod(row[index]);
            } catch (const std::exception&) {
            }
        } else if (column.rfind("prob_", 0) == 0) {
            try {
                outcome.probabilities.emplace_back(column.substr(5), std::stod(row[index]));
            } catch (const std::exception&) {
            }
        }
    }
    return outcome.classId >= 0 || !outcome.className.empty();
}

}  // namespace

bool isSupportedMode(const std::string& mode) {
    return mode == "sequential" || mode == "openmp" || mode == "mpi" || mode == "hybrid";
}

std::string detectImageFormat(const std::string& bytes) {
    if (bytes.size() >= 3 && static_cast<unsigned char>(bytes[0]) == 0xFF &&
        static_cast<unsigned char>(bytes[1]) == 0xD8 &&
        static_cast<unsigned char>(bytes[2]) == 0xFF) {
        return "jpeg";
    }
    if (bytes.size() >= 8 && static_cast<unsigned char>(bytes[0]) == 0x89 &&
        bytes.compare(1, 3, "PNG") == 0) {
        return "png";
    }
    if (bytes.size() >= 12 && bytes.compare(0, 4, "RIFF") == 0 &&
        bytes.compare(8, 4, "WEBP") == 0) {
        return "webp";
    }
    return {};
}

ProcessOutcome runProcess(const std::vector<std::string>& command,
                          const std::vector<std::pair<std::string, std::string>>& environment,
                          int timeoutSeconds) {
    ProcessOutcome outcome;
    if (command.empty()) {
        outcome.spawnFailed = true;
        return outcome;
    }

    int outputPipe[2];
    int errorPipe[2];
    if (::pipe(outputPipe) != 0 || ::pipe(errorPipe) != 0) {
        outcome.spawnFailed = true;
        return outcome;
    }

    const auto start = std::chrono::steady_clock::now();

    const pid_t pid = ::fork();
    if (pid < 0) {
        outcome.spawnFailed = true;
        ::close(outputPipe[0]);
        ::close(outputPipe[1]);
        ::close(errorPipe[0]);
        ::close(errorPipe[1]);
        return outcome;
    }

    if (pid == 0) {
        ::setpgid(0, 0);
        ::dup2(outputPipe[1], STDOUT_FILENO);
        ::dup2(errorPipe[1], STDERR_FILENO);
        ::close(outputPipe[0]);
        ::close(outputPipe[1]);
        ::close(errorPipe[0]);
        ::close(errorPipe[1]);

        std::vector<std::string> environmentStrings;
        for (char** entry = environ; entry != nullptr && *entry != nullptr; ++entry) {
            const std::string current(*entry);
            bool overridden = false;
            for (const auto& override : environment) {
                if (current.rfind(override.first + "=", 0) == 0) {
                    overridden = true;
                    break;
                }
            }
            if (!overridden) {
                environmentStrings.push_back(current);
            }
        }
        for (const auto& override : environment) {
            environmentStrings.push_back(override.first + "=" + override.second);
        }

        std::vector<char*> arguments;
        arguments.reserve(command.size() + 1);
        for (const auto& argument : command) {
            arguments.push_back(const_cast<char*>(argument.c_str()));
        }
        arguments.push_back(nullptr);

        std::vector<char*> environmentPointers;
        environmentPointers.reserve(environmentStrings.size() + 1);
        for (auto& entry : environmentStrings) {
            environmentPointers.push_back(const_cast<char*>(entry.c_str()));
        }
        environmentPointers.push_back(nullptr);

        ::execvpe(command.front().c_str(), arguments.data(), environmentPointers.data());
        ::_exit(127);
    }

    ::setpgid(pid, pid);
    ::close(outputPipe[1]);
    ::close(errorPipe[1]);

    pollfd descriptors[2];
    descriptors[0].fd = outputPipe[0];
    descriptors[0].events = POLLIN;
    descriptors[1].fd = errorPipe[0];
    descriptors[1].events = POLLIN;

    bool outputOpen = true;
    bool errorOpen = true;
    char buffer[8192];

    while (outputOpen || errorOpen) {
        const int ready = ::poll(descriptors, 2, 200);
        if (ready < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }

        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (elapsed > timeoutSeconds) {
            outcome.timedOut = true;
            ::kill(-pid, SIGKILL);
            ::kill(pid, SIGKILL);
            break;
        }

        for (pollfd& descriptor : descriptors) {
            if (descriptor.revents == 0) {
                continue;
            }
            const ssize_t received = ::read(descriptor.fd, buffer, sizeof(buffer));
            if (received > 0) {
                if (descriptor.fd == outputPipe[0]) {
                    outcome.standardOutput.append(buffer, static_cast<std::size_t>(received));
                } else {
                    outcome.standardError.append(buffer, static_cast<std::size_t>(received));
                }
            } else if (received == 0) {
                if (descriptor.fd == outputPipe[0]) {
                    outputOpen = false;
                } else {
                    errorOpen = false;
                }
            }
        }
    }

    int status = 0;
    ::waitpid(pid, &status, 0);
    outcome.exitCode = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    outcome.wallMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    ::close(outputPipe[0]);
    ::close(errorPipe[0]);
    return outcome;
}

AnalysisOutcome analyzeImage(const AnalyzerConfig& config, const std::string& imageBytes,
                              const std::string& mode) {
    AnalysisOutcome outcome;
    outcome.mode = mode;

    if (!isSupportedMode(mode)) {
        outcome.error = "Modalidad no soportada. Use sequential, openmp, mpi o hybrid.";
        outcome.errorStatus = 422;
        return outcome;
    }

    if (g_activeAnalyses.load() >= kMaxConcurrentAnalyses) {
        outcome.error = "El backend esta ejecutando demasiados analisis a la vez. Intenta de nuevo.";
        outcome.errorStatus = 503;
        return outcome;
    }
    const ActiveAnalysisGuard activeGuard;

    std::unique_lock<std::mutex> distributedLock;
    if (mode == "mpi" || mode == "hybrid") {
        distributedLock = std::unique_lock<std::mutex>(g_distributedMutex, std::try_to_lock);
        if (!distributedLock.owns_lock()) {
            outcome.error =
                "Ya hay un analisis distribuido en curso (MPI o hibrida). Espera a que termine.";
            outcome.errorStatus = 409;
            return outcome;
        }
    }

    const std::string format = detectImageFormat(imageBytes);
    if (format.empty()) {
        outcome.error = "El archivo no es una imagen JPG, PNG o WebP válida.";
        outcome.errorStatus = 415;
        return outcome;
    }
    if (imageBytes.size() > config.maxImageBytes) {
        outcome.error = "La imagen supera el límite de " +
                        std::to_string(config.maxImageBytes / (1024 * 1024)) + " MB.";
        outcome.errorStatus = 413;
        return outcome;
    }

    std::error_code error;
    std::filesystem::create_directories(config.uploadDir, error);

    const std::string baseName = randomToken();
    const std::string imagePath =
        (std::filesystem::path(config.uploadDir) / (baseName + "." + format)).string();

    TemporaryFiles temporaryFiles;
    temporaryFiles.add(imagePath);

    if (!writeFile(imagePath, imageBytes)) {
        outcome.error = "No se pudo guardar la imagen temporal.";
        return outcome;
    }

    std::vector<std::string> command;
    std::vector<std::pair<std::string, std::string>> environment;
    std::string csvPath;

    if (mode == "sequential" || mode == "openmp") {
        const std::string binary = binaryPath(
            config, mode == "sequential" ? "maizvision_inference_sequential"
                                         : "maizvision_inference_openmp");
        command = {binary,   "--model", config.modelPath, "--image", imagePath,
                   "--threads", mode == "sequential" ? "1" : "2"};
    } else {
        const std::string binary = binaryPath(
            config, mode == "mpi" ? "maizvision_inference_mpi" : "maizvision_inference_hybrid");

        const std::string manifestPath =
            (std::filesystem::path(config.uploadDir) / (baseName + ".manifest.csv")).string();
        csvPath = (std::filesystem::path(config.uploadDir) / (baseName + ".predictions.csv"))
                      .string();
        temporaryFiles.add(manifestPath);
        temporaryFiles.add(csvPath);

        std::ostringstream manifest;
        manifest << "image_path,true_id,true_class\n" << imagePath << ",,\n";
        if (!writeFile(manifestPath, manifest.str())) {
            outcome.error = "No se pudo preparar el manifiesto para MPI.";
            return outcome;
        }

        command = {"mpirun",     "--hostfile", config.hostfile, "-np",
                   std::to_string(config.mpiRanks), binary,
                   "--model",    config.modelPath,  "--manifest",
                   manifestPath, "--output",      csvPath};
        if (mode == "hybrid") {
            command.emplace_back("--threads");
            command.emplace_back("2");
        }
        environment.emplace_back("OMPI_MCA_rmaps_base_mapping_policy", "node");
    }

    outcome.command = command;

    const ProcessOutcome process =
        runProcess(command, environment, config.timeoutSeconds);
    outcome.wallMs = process.wallMs;

    if (process.spawnFailed) {
        outcome.error = "No se pudo lanzar el proceso de inferencia.";
        return outcome;
    }
    if (process.timedOut) {
        outcome.error = "La inferencia superó el tiempo máximo de " +
                        std::to_string(config.timeoutSeconds) + " segundos.";
        return outcome;
    }
    if (process.exitCode != 0) {
        outcome.error = "El clasificador terminó con código " +
                        std::to_string(process.exitCode) + ". " +
                        (process.standardError.empty() ? std::string()
                                                       : process.standardError.substr(
                                                             0, 500));
        return outcome;
    }

    const std::map<std::string, std::string> values = parseKeyValues(process.standardOutput);

    if (mode == "mpi" || mode == "hybrid") {
        std::string csvContent;
        if (!readFile(csvPath, csvContent)) {
            outcome.error = "MPI no generó el archivo de predicciones.";
            return outcome;
        }
        if (!fillPredictionFromCsv(csvContent, outcome)) {
            outcome.error = "No se pudo interpretar la salida de predicciones.";
            return outcome;
        }
        outcome.workMs = toDouble(values, "distributed_ms");
        outcome.ranks = static_cast<int>(toDouble(values, "ranks"));
    } else {
        fillPrediction(values, outcome);
        outcome.workMs = mode == "sequential" ? toDouble(values, "total_ms")
                                              : toDouble(values, "parallel_region_ms");
    }

    outcome.modelLoadMs = toDouble(values, "model_load_ms");

    for (const auto& entry : values) {
        outcome.metrics.emplace_back(entry.first, entry.second);
    }

    if (outcome.classId < 0 && outcome.className.empty()) {
        outcome.error = "El clasificador no devolvió una predicción interpretable.";
        return outcome;
    }

    outcome.ok = true;
    return outcome;
}

std::unique_ptr<PersistentClassifier> createPersistentClassifier(const AnalyzerConfig& config,
                                                                  std::string* error) {
    auto classifier = std::make_unique<PersistentClassifier>();
    const auto start = std::chrono::steady_clock::now();
    try {
        std::vector<std::string> classNames(kModelClassNames.begin(), kModelClassNames.end());
        classifier->classifier = std::make_unique<maizvision::OnnxClassifier>(config.modelPath, 1, kModelNumClasses, classNames);
    } catch (const std::exception& exception) {
        if (error != nullptr) {
            *error = exception.what();
        }
        return nullptr;
    }
    const auto end = std::chrono::steady_clock::now();
    classifier->modelLoadMs =
        std::chrono::duration<double, std::milli>(end - start).count();

    // Cargar el gate binario (opcional: si no existe, se usa solo el heuristico).
    std::ifstream leafFile(config.leafGateModelPath);
    if (leafFile.good()) {
        leafFile.close();
        const auto leafStart = std::chrono::steady_clock::now();
        try {
            std::vector<std::string> leafNames = {"HOJA_MAIZ", "NO_HOJA_MAIZ"};
            classifier->leafGate = std::make_unique<maizvision::OnnxClassifier>(
                config.leafGateModelPath, 1, 2, leafNames);
            const auto leafEnd = std::chrono::steady_clock::now();
            classifier->leafGateLoadMs =
                std::chrono::duration<double, std::milli>(leafEnd - leafStart).count();
            std::cout << "[backend] gate binario cargado en "
                      << classifier->leafGateLoadMs << " ms" << std::endl;
        } catch (const std::exception& exception) {
            std::cerr << "[backend] ADVERTENCIA: no se pudo cargar el gate binario: "
                      << exception.what() << std::endl;
            classifier->leafGate.reset();
        }
    } else {
        std::cout << "[backend] gate binario no encontrado en " << config.leafGateModelPath
                  << " (se usa solo el gate heuristico)" << std::endl;
    }
    return classifier;
}

AnalysisOutcome analyzeImagePersistent(PersistentClassifier& classifier,
                                       const AnalyzerConfig& config,
                                       const std::string& imageBytes,
                                       const std::string& mode) {
    AnalysisOutcome outcome;
    outcome.mode = mode;
    outcome.modelLoadMs = classifier.modelLoadMs;

    const auto wallStart = std::chrono::steady_clock::now();

    // Decodificar la imagen en memoria.
    cv::Mat rgb;
    try {
        std::vector<uchar> buffer(imageBytes.begin(), imageBytes.end());
        const cv::Mat bgr = cv::imdecode(buffer, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (bgr.empty()) {
            throw std::invalid_argument("No se pudo decodificar la imagen");
        }
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    } catch (const std::exception& exception) {
        outcome.error = exception.what();
        outcome.errorStatus = 422;
        return outcome;
    }

    // Gate de calidad de Worker1 (heuristico OpenCV).
    const maizvision::QualityGateResult gate =
        maizvision::evaluateQuality(rgb, maizvision::QualityGateConfig{});
    if (!gate.valid) {
        outcome.ok = true;
        outcome.valid = false;
        outcome.reason = gate.reason;
        outcome.wallMs = gate.stageMs;
        return outcome;
    }

    // Gate binario (modelo HOJA_MAIZ / NO_HOJA_MAIZ), si esta disponible.
    if (classifier.leafGate != nullptr) {
        try {
            maizvision::ImageTensor leafTensor =
                maizvision::preprocessRgb(rgb, classifier.preprocessConfig);
            maizvision::Prediction leafPred = classifier.leafGate->predict(leafTensor);
            if (leafPred.classId == 1) {  // NO_HOJA_MAIZ
                outcome.ok = true;
                outcome.valid = false;
                outcome.reason = "no_leaf";
                outcome.wallMs = gate.stageMs;
                return outcome;
            }
        } catch (const std::exception& e) {
            outcome.error = std::string("Error de validacion de hoja: ") + e.what();
            outcome.errorStatus = 503;
            return outcome;
        }
    } else {
        outcome.error = "Modelo de validacion de hoja no disponible";
        outcome.errorStatus = 503;
        return outcome;
    }

    // Preprocesar la imagen para el modelo.
    maizvision::ImageTensor tensor;
    try {
        tensor = maizvision::preprocessRgb(rgb, classifier.preprocessConfig);
    } catch (const std::exception& exception) {
        outcome.error = exception.what();
        outcome.errorStatus = 422;
        return outcome;
    }

    const auto inferenceStart = std::chrono::steady_clock::now();
    maizvision::Prediction prediction;
    try {
        prediction = classifier.classifier->predict(tensor);
    } catch (const std::exception& exception) {
        outcome.error = exception.what();
        outcome.errorStatus = 500;
        return outcome;
    }
    const auto inferenceEnd = std::chrono::steady_clock::now();

    outcome.ok = true;
    outcome.classId = prediction.classId;
    outcome.className = prediction.className;
    outcome.confidence = prediction.confidence;
    for (std::size_t index = 0; index < prediction.probabilities.size(); ++index) {
        outcome.probabilities.emplace_back(
            maizvision::kModelClassNames[index], prediction.probabilities[index]);
    }
    outcome.workMs =
        std::chrono::duration<double, std::milli>(inferenceEnd - inferenceStart).count();
    outcome.wallMs =
        std::chrono::duration<double, std::milli>(inferenceEnd - wallStart).count();
    outcome.ranks = 0;
    return outcome;
}

}  // namespace maizvision::backend
