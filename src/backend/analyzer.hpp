#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace maizvision::backend {

struct AnalyzerConfig {
    std::string modelPath = "/cluster/fase27/model.onnx";
    std::string binDir = "/cluster/fase27/bin";
    std::string uploadDir = "/cluster/fase27/uploads";
    std::string hostfile = "/opt/maizvision/etc/mpi_hostfile";
    int mpiRanks = 3;
    int timeoutSeconds = 120;
    std::size_t maxImageBytes = 10ULL * 1024ULL * 1024ULL;
};

struct ProcessOutcome {
    int exitCode = -1;
    bool timedOut = false;
    bool spawnFailed = false;
    std::string standardOutput;
    std::string standardError;
    double wallMs = 0.0;
};

struct AnalysisOutcome {
    bool ok = false;
    std::string error;
    int errorStatus = 500;
    std::string mode;
    std::string className;
    int classId = -1;
    double confidence = 0.0;
    std::vector<std::pair<std::string, double>> probabilities;
    double workMs = 0.0;
    double wallMs = 0.0;
    double modelLoadMs = 0.0;
    int ranks = 0;
    std::vector<std::pair<std::string, std::string>> metrics;
    std::vector<std::string> command;
};

bool isSupportedMode(const std::string& mode);

std::string detectImageFormat(const std::string& bytes);

ProcessOutcome runProcess(const std::vector<std::string>& command,
                          const std::vector<std::pair<std::string, std::string>>& environment,
                          int timeoutSeconds);

AnalysisOutcome analyzeImage(const AnalyzerConfig& config, const std::string& imageBytes,
                              const std::string& mode);

}  // namespace maizvision::backend
