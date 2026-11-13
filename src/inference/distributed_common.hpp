#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

#include "inference/onnx_classifier.hpp"

namespace maizvision::distributed {

inline constexpr std::size_t kMaxTaskPath = 1024;
inline constexpr std::size_t kMaxErrorMessage = 512;
inline constexpr std::size_t kMaxHostName = 128;

struct Options {
    std::string model;
    std::string manifest;
    std::string imageRoot;
    std::string output;
    int threads = 1;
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

struct Task {
    int index = -1;
    int trueId = -1;
    char imagePath[kMaxTaskPath]{};
};

struct ResultRecord {
    int index = -1;
    int classId = -1;
    float confidence = 0.0F;
    std::array<float, 5> probabilities{};
    double readMs = 0.0;
    double preprocessMs = 0.0;
    double inferenceMs = 0.0;
};

struct WorkerStats {
    int rank = -1;
    int images = 0;
    int errors = 0;
    int requestedThreads = 1;
    int actualThreads = 1;
    double modelLoadMs = 0.0;
    double processMs = 0.0;
    long maxRssKb = 0;
    unsigned long long cgroupPeakBytes = 0;
    char host[kMaxHostName]{};
    char firstError[kMaxErrorMessage]{};
};

Options parseOptions(int argc, char** argv, bool hybrid);

void printUsage(const std::string& program, bool hybrid);

std::vector<ManifestRow> readManifest(const std::string& path);

std::string resolveImagePath(const std::string& imageRoot, const std::string& imagePath);

ImageRun runImage(const std::string& path, maizvision::OnnxClassifier& classifier);

ResultRecord makeResultRecord(int index, const ImageRun& run);

ImageRun makeImageRun(const ResultRecord& record);

void writeCsvHeader(std::ostream& output);

void writeCsvRow(std::ostream& output, const ManifestRow& row, const ImageRun& run);

std::vector<int> computeCounts(int total, int ranks);

std::vector<int> computeDisplacements(const std::vector<int>& counts);

long maximumResidentSetKb();

unsigned long long readUint64File(const std::string& path);

}  // namespace maizvision::distributed
