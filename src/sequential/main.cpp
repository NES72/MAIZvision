#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "core/centroid_classifier.hpp"
#include "core/dataset.hpp"
#include "core/metrics.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double toMilliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::uint64_t parseUnsigned(const std::string& value, const char* name) {
    try {
        return std::stoull(value);
    } catch (...) {
        std::cerr << "Valor inválido para " << name << ": " << value << '\n';
        std::throw_with_nested(std::invalid_argument("invalid unsigned argument"));
    }
}

std::size_t parseSize(const std::string& value, const char* name) {
    const std::uint64_t parsed = parseUnsigned(value, name);
    if (parsed == 0) {
        std::cerr << name << " debe ser mayor que cero\n";
        std::throw_with_nested(std::invalid_argument("size must be positive"));
    }
    return static_cast<std::size_t>(parsed);
}

}  // namespace

int main(int argc, char** argv) {
    std::unordered_map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--", 0) == 0 && i + 1 < argc) {
            args[arg.substr(2)] = argv[++i];
        } else {
            std::cerr << "Uso: maizvision_sequential [--train N] [--test N] [--seed S] [--features F]\n";
            return 2;
        }
    }

    std::size_t trainSamples = maizvision::kDefaultTrainSamples;
    std::size_t testSamples = maizvision::kDefaultTestSamples;
    std::uint64_t seed = 42;
    int features = maizvision::kDefaultFeatureCount;

    try {
        if (args.find("train") != args.end()) trainSamples = parseSize(args.at("train"), "train");
        if (args.find("test") != args.end()) testSamples = parseSize(args.at("test"), "test");
        if (args.find("seed") != args.end()) seed = parseUnsigned(args.at("seed"), "seed");
        if (args.find("features") != args.end()) {
            features = static_cast<int>(parseSize(args.at("features"), "features"));
        }
    } catch (...) {
        return 2;
    }

    const auto totalStart = Clock::now();

    const auto generationStart = Clock::now();
    maizvision::SyntheticDataGenerator generator(seed, features, maizvision::kNumClasses);
    const maizvision::SyntheticSplit split = generator.generateSplit(trainSamples, testSamples);
    const auto generationEnd = Clock::now();

    const auto trainStart = Clock::now();
    maizvision::CentroidClassifier classifier(features, maizvision::kNumClasses);
    classifier.train(split.train);
    const auto trainEnd = Clock::now();

    const auto classifyStart = Clock::now();
    const std::vector<int> predictions = classifier.predictBatch(split.test);
    std::vector<int> truths;
    truths.reserve(split.test.size());
    for (const maizvision::Sample& sample : split.test) {
        truths.push_back(sample.label);
    }
    const auto classifyEnd = Clock::now();

    const maizvision::ClassificationMetrics metrics =
        maizvision::evaluatePredictions(predictions, truths, maizvision::kNumClasses);
    const auto totalEnd = Clock::now();

    std::cout << "MaizVision — baseline secuencial Nearest Centroid\n";
    std::cout << "seed=" << seed << " train=" << split.train.size() << " test=" << split.test.size()
              << " features=" << features << " classes=" << maizvision::kNumClasses << '\n';
    std::cout << "generation_ms=" << toMilliseconds(generationStart, generationEnd) << '\n';
    std::cout << "training_ms=" << toMilliseconds(trainStart, trainEnd) << '\n';
    std::cout << "classification_ms=" << toMilliseconds(classifyStart, classifyEnd) << '\n';
    std::cout << "total_ms=" << toMilliseconds(totalStart, totalEnd) << '\n';
    std::cout << "correct=" << metrics.correct << " incorrect=" << metrics.incorrect
              << " accuracy=" << metrics.accuracy << '\n';
    std::cout << "confusion_matrix(truth_rows x predicted_cols)\n";
    for (const auto& row : metrics.confusionMatrix) {
        for (int value : row) {
            std::cout << value << '\t';
        }
        std::cout << '\n';
    }
    std::cout << "per_class\n";
    for (int c = 0; c < maizvision::kNumClasses; ++c) {
        const std::size_t uc = static_cast<std::size_t>(c);
        std::cout << c << ' ' << maizvision::kClassNames[uc] << " precision=" << metrics.precision[uc]
                  << " recall=" << metrics.recall[uc] << " f1=" << metrics.f1Score[uc] << '\n';
    }

    return 0;
}
