#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "backend/analyzer.hpp"
#include "backend/http_server.hpp"
#include "backend/multipart.hpp"

namespace maizvision::backend {

namespace {

std::string jsonEscape(const std::string& value) {
    std::ostringstream stream;
    for (const unsigned char character : value) {
        switch (character) {
            case '"':
                stream << "\\\"";
                break;
            case '\\':
                stream << "\\\\";
                break;
            case '\n':
                stream << "\\n";
                break;
            case '\r':
                stream << "\\r";
                break;
            case '\t':
                stream << "\\t";
                break;
            default:
                if (character < 0x20) {
                    stream << "\\u00" << std::hex << (static_cast<int>(character) & 0xFF)
                           << std::dec;
                } else {
                    stream << character;
                }
        }
    }
    return stream.str();
}

std::string jsonString(const std::string& value) {
    return "\"" + jsonEscape(value) + "\"";
}

std::string jsonNumber(double value) {
    std::ostringstream stream;
    stream.setf(std::ios::fixed);
    stream.precision(6);
    stream << value;
    std::string text = stream.str();
    if (text == "-0.000000") {
        text = "0.000000";
    }
    return text;
}

std::string jsonBool(bool value) { return value ? "true" : "false"; }

std::string jsonInteger(long long value) { return std::to_string(value); }

std::string joinMembers(const std::vector<std::pair<std::string, std::string>>& members) {
    std::string result = "{";
    for (std::size_t index = 0; index < members.size(); ++index) {
        if (index > 0) {
            result += ",";
        }
        result += jsonString(members[index].first) + ":" + members[index].second;
    }
    result += "}";
    return result;
}

std::string jsonArray(const std::vector<std::string>& items) {
    std::string result = "[";
    for (std::size_t index = 0; index < items.size(); ++index) {
        if (index > 0) {
            result += ",";
        }
        result += items[index];
    }
    result += "]";
    return result;
}

std::string environmentValue(const std::string& name, const std::string& fallback) {
    const char* value = std::getenv(name.c_str());
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    return value;
}

int environmentNumber(const std::string& name, int fallback) {
    const char* value = std::getenv(name.c_str());
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    try {
        return std::stoi(value);
    } catch (const std::exception&) {
        return fallback;
    }
}

std::vector<std::string> splitList(const std::string& value) {
    std::vector<std::string> items;
    std::string current;
    std::istringstream stream(value);
    while (std::getline(stream, current, ',')) {
        const std::size_t start = current.find_first_not_of(" \t");
        const std::size_t end = current.find_last_not_of(" \t");
        if (start == std::string::npos) {
            continue;
        }
        items.push_back(current.substr(start, end - start + 1));
    }
    return items;
}

std::string currentUtcTimestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm parts{};
    gmtime_r(&now, &parts);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &parts);
    return buffer;
}

bool fileExists(const std::string& path) {
    std::error_code error;
    return std::filesystem::exists(path, error);
}

bool isExecutableFile(const std::string& path) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        return false;
    }
    const auto permissions = std::filesystem::status(path, error).permissions();
    if (error) {
        return false;
    }
    return (permissions & std::filesystem::perms::owner_exec) !=
               std::filesystem::perms::none ||
           (permissions & std::filesystem::perms::group_exec) !=
               std::filesystem::perms::none ||
           (permissions & std::filesystem::perms::others_exec) != std::filesystem::perms::none;
}

std::size_t fileSize(const std::string& path) {
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    return error ? 0 : size;
}

bool directoryIsWritable(const std::string& path) {
    std::error_code error;
    std::filesystem::create_directories(path, error);
    if (error) {
        return false;
    }
    const std::string probe = (std::filesystem::path(path) / ".write_probe").string();
    std::ofstream output(probe);
    if (!output) {
        return false;
    }
    output << "ok";
    output.close();
    std::filesystem::remove(probe, error);
    return true;
}

std::vector<std::string> readHostfileHosts(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        return {};
    }
    std::vector<std::string> hosts;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const std::size_t space = line.find(' ');
        hosts.push_back(space == std::string::npos ? line : line.substr(0, space));
    }
    return hosts;
}

std::string buildHealthReport(const AnalyzerConfig& config) {
    const bool modelAvailable = fileExists(config.modelPath) && fileSize(config.modelPath) > 0;

    const std::vector<std::pair<std::string, std::string>> binaries = {
        {"sequential", jsonBool(isExecutableFile(
                           (std::filesystem::path(config.binDir) / "maizvision_inference_sequential")
                               .string()))},
        {"openmp", jsonBool(isExecutableFile(
                       (std::filesystem::path(config.binDir) / "maizvision_inference_openmp")
                           .string()))},
        {"mpi", jsonBool(isExecutableFile(
                   (std::filesystem::path(config.binDir) / "maizvision_inference_mpi").string()))},
        {"hybrid", jsonBool(isExecutableFile(
                     (std::filesystem::path(config.binDir) / "maizvision_inference_hybrid")
                         .string()))},
    };
    bool allBinaries = true;
    for (const auto& binary : binaries) {
        if (binary.second == "false") {
            allBinaries = false;
        }
    }

    const bool mpirunAvailable =
        fileExists("/usr/bin/mpirun") || fileExists("/usr/local/bin/mpirun");
    const bool hostfileAvailable = fileExists(config.hostfile);
    const std::vector<std::string> hosts = readHostfileHosts(config.hostfile);
    const bool mpiAvailable = mpirunAvailable && hostfileAvailable && !hosts.empty();

    const bool uploadWritable = directoryIsWritable(config.uploadDir);

    std::vector<std::pair<std::string, std::string>> members;
    members.emplace_back(
        "status", jsonString(modelAvailable && allBinaries && mpiAvailable && uploadWritable
                                  ? "ok"
                                  : "degraded"));
    members.emplace_back("service", jsonString("maizvision-backend"));
    members.emplace_back("version", jsonString("1.0.0"));
    members.emplace_back("timestamp_utc", jsonString(currentUtcTimestamp()));

    std::vector<std::pair<std::string, std::string>> modelMembers;
    modelMembers.emplace_back("available", jsonBool(modelAvailable));
    modelMembers.emplace_back("path", jsonString(config.modelPath));
    modelMembers.emplace_back("bytes",
                              jsonInteger(static_cast<long long>(fileSize(config.modelPath))));
    members.emplace_back("model", joinMembers(modelMembers));

    std::vector<std::pair<std::string, std::string>> binaryMembers;
    binaryMembers.emplace_back("available", jsonBool(allBinaries));
    binaryMembers.emplace_back("directory", jsonString(config.binDir));
    binaryMembers.emplace_back("items", joinMembers(binaries));
    members.emplace_back("binaries", joinMembers(binaryMembers));

    std::vector<std::string> quotedHosts;
    for (const auto& host : hosts) {
        quotedHosts.push_back(jsonString(host));
    }

    std::vector<std::pair<std::string, std::string>> mpiMembers;
    mpiMembers.emplace_back("available", jsonBool(mpiAvailable));
    mpiMembers.emplace_back("mpirun_available", jsonBool(mpirunAvailable));
    mpiMembers.emplace_back("hostfile", jsonString(config.hostfile));
    mpiMembers.emplace_back("ranks", jsonInteger(config.mpiRanks));
    mpiMembers.emplace_back("hosts", jsonArray(quotedHosts));
    members.emplace_back("mpi", joinMembers(mpiMembers));

    std::vector<std::pair<std::string, std::string>> uploadMembers;
    uploadMembers.emplace_back("available", jsonBool(uploadWritable));
    uploadMembers.emplace_back("path", jsonString(config.uploadDir));
    members.emplace_back("upload_dir", joinMembers(uploadMembers));

    std::vector<std::pair<std::string, std::string>> runtimeMembers;
    runtimeMembers.emplace_back("hostname", jsonString("master"));
    runtimeMembers.emplace_back(
        "max_image_bytes", jsonInteger(static_cast<long long>(config.maxImageBytes)));
    runtimeMembers.emplace_back("timeout_seconds", jsonInteger(config.timeoutSeconds));
    members.emplace_back("runtime", joinMembers(runtimeMembers));

    return joinMembers(members);
}

std::string normalizePath(const std::string& path) {
    if (path.rfind("/api", 0) == 0) {
        const std::string trimmed = path.substr(4);
        return trimmed.empty() ? "/" : trimmed;
    }
    return path;
}

}  // namespace

int main() {
    AnalyzerConfig config;
    config.modelPath = environmentValue("MAIZVISION_MODEL", config.modelPath);
    config.binDir = environmentValue("MAIZVISION_BIN_DIR", config.binDir);
    config.uploadDir = environmentValue("MAIZVISION_UPLOAD_DIR", config.uploadDir);
    config.hostfile = environmentValue("MAIZVISION_MPI_HOSTFILE", config.hostfile);
    config.mpiRanks = environmentNumber("MAIZVISION_MPI_RANKS", config.mpiRanks);
    config.timeoutSeconds = environmentNumber("MAIZVISION_TIMEOUT_SECONDS", config.timeoutSeconds);

    const int port = environmentNumber("MAIZVISION_BACKEND_PORT", 8000);
    const std::string bindAddress = environmentValue("MAIZVISION_BACKEND_HOST", "0.0.0.0");
    const std::vector<std::string> allowedOrigins = splitList(environmentValue(
        "MAIZVISION_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,"
        "http://127.0.0.1:4173"));

    const std::size_t maxBodyBytes = 12ULL * 1024ULL * 1024ULL;

    std::cout << "[backend] modelo: " << config.modelPath << std::endl;
    std::cout << "[backend] binarios: " << config.binDir << std::endl;
    std::cout << "[backend] subidas: " << config.uploadDir << std::endl;
    std::cout << "[backend] hostfile: " << config.hostfile
              << " (ranks=" << config.mpiRanks << ")" << std::endl;

    // F2: clasificador persistente. El modelo se carga UNA vez al arrancar.
    std::string classifierError;
    auto persistentClassifier = createPersistentClassifier(config, &classifierError);
    if (persistentClassifier == nullptr) {
        std::cerr << "[backend] ADVERTENCIA: no se pudo crear el clasificador persistente: "
                  << classifierError << std::endl;
        std::cerr << "[backend] se usara el modo legacy (fork) para sequential/openmp"
                  << std::endl;
    } else {
        std::cout << "[backend] clasificador persistente cargado en "
                  << persistentClassifier->modelLoadMs << " ms" << std::endl;
    }

    HttpServer server(
        bindAddress, port, maxBodyBytes,
        [&config, &persistentClassifier, allowedOrigins](const HttpRequest& request) -> HttpResponse {
            HttpResponse response;

            const std::string origin = request.header("origin");
            if (!origin.empty()) {
                for (const auto& allowed : allowedOrigins) {
                    if (allowed == origin) {
                        response.extraHeaders.emplace_back("Access-Control-Allow-Origin", origin);
                        response.extraHeaders.emplace_back("Vary", "Origin");
                        break;
                    }
                }
            }
            response.extraHeaders.emplace_back("Access-Control-Allow-Methods",
                                               "GET, POST, OPTIONS");
            response.extraHeaders.emplace_back("Access-Control-Allow-Headers", "Content-Type");

            if (request.method == "OPTIONS") {
                response.status = 204;
                response.contentType = "text/plain; charset=utf-8";
                return response;
            }

            const std::string path = normalizePath(request.path);

            if (request.method == "GET" && path == "/health") {
                response.status = 200;
                response.body = buildHealthReport(config);
                return response;
            }

            if (request.method == "POST" && path == "/analyze") {
                const std::string contentType = request.header("content-type");
                const std::string boundary = extractBoundary(contentType);
                if (boundary.empty()) {
                    response.status = 415;
                    response.body =
                        "{\"error\":\"Se requiere multipart/form-data con la imagen\"}";
                    return response;
                }

                const std::vector<MultipartPart> parts = parseMultipart(request.body, boundary);
                const MultipartPart* imagePart = nullptr;
                std::string mode;
                for (const auto& part : parts) {
                    if (part.name == "image" && !part.filename.empty()) {
                        imagePart = &part;
                    } else if (part.name == "mode") {
                        mode = part.data;
                    }
                }

                if (imagePart == nullptr) {
                    response.status = 422;
                    response.body = "{\"error\":\"No se recibió el campo 'image'\"}";
                    return response;
                }
                if (mode.empty()) {
                    response.status = 422;
                    response.body = "{\"error\":\"No se recibió el campo 'mode'\"}";
                    return response;
                }
                if (!isSupportedMode(mode)) {
                    response.status = 422;
                    response.body =
                        "{\"error\":\"Modalidad inválida. Use sequential, openmp, mpi o hybrid\"}";
                    return response;
                }
                if (imagePart->data.empty()) {
                    response.status = 422;
                    response.body = "{\"error\":\"El archivo de imagen está vacío\"}";
                    return response;
                }

                // F2: para sequential/openmp usar el clasificador persistente si esta
                // disponible (sin fork ni recarga del modelo). mpi/hybrid siguen
                // usando analyzeImage (fork + mpirun).
                AnalysisOutcome outcome;
                if (persistentClassifier != nullptr &&
                    (mode == "sequential" || mode == "openmp")) {
                    outcome = analyzeImagePersistent(*persistentClassifier, config,
                                                     imagePart->data, mode);
                } else {
                    outcome = analyzeImage(config, imagePart->data, mode);
                }
                if (!outcome.ok) {
                    response.status = outcome.errorStatus;
                    response.body = "{\"error\":" + jsonString(outcome.error) + ",\"mode\":" +
                                    jsonString(outcome.mode) + "}";
                    return response;
                }

                // F3: si el gate de Worker1 rechazo el fotograma, devolver un
                // diagnostico no valido sin clasificacion.
                if (!outcome.valid) {
                    std::vector<std::pair<std::string, std::string>> rejectedMembers;
                    rejectedMembers.emplace_back("valid", "false");
                    rejectedMembers.emplace_back("reason", jsonString(outcome.reason));
                    rejectedMembers.emplace_back("mode", jsonString(outcome.mode));
                    rejectedMembers.emplace_back("wall_ms", jsonNumber(outcome.wallMs));
                    response.status = 200;
                    response.body = joinMembers(rejectedMembers);
                    return response;
                }

                std::vector<std::string> probabilityItems;
                for (const auto& probability : outcome.probabilities) {
                    probabilityItems.push_back(
                        "{" + jsonString("class_name") + ":" + jsonString(probability.first) + "," +
                        jsonString("probability") + ":" + jsonNumber(probability.second) + "}");
                }

                std::vector<std::pair<std::string, std::string>> members;
                members.emplace_back("valid", outcome.valid ? "true" : "false");
                members.emplace_back("reason", jsonString(outcome.reason));
                members.emplace_back("class_id", jsonInteger(outcome.classId));
                members.emplace_back("class_name", jsonString(outcome.className));
                members.emplace_back("confidence", jsonNumber(outcome.confidence));
                members.emplace_back("probabilities", jsonArray(probabilityItems));
                members.emplace_back("mode", jsonString(outcome.mode));
                members.emplace_back("work_ms", jsonNumber(outcome.workMs));
                members.emplace_back("wall_ms", jsonNumber(outcome.wallMs));
                members.emplace_back("model_load_ms", jsonNumber(outcome.modelLoadMs));
                members.emplace_back("ranks", jsonInteger(outcome.ranks));
                members.emplace_back("filename", jsonString(imagePart->filename));

                response.status = 200;
                response.body = joinMembers(members);
                return response;
            }

            response.status = 404;
            response.body = "{\"error\":\"Ruta no encontrada\"}";
            return response;
        });

    try {
        server.run();
    } catch (const std::exception& error) {
        std::cerr << "[backend] error fatal: " << error.what() << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace maizvision::backend

int main() { return maizvision::backend::main(); }
