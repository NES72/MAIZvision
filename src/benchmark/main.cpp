#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/centroid_classifier.hpp"
#include "core/dataset.hpp"
#include "core/metrics.hpp"
#include "openmp/centroid_classifier_omp.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Stats {
    double mean = 0.0;
    double median = 0.0;
    double stdev = 0.0;
    double min = 0.0;
    double max = 0.0;
};

double toMilliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

Stats summarize(std::vector<double> values) {
    Stats stats;
    if (values.empty()) return stats;

    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    stats.mean = sum / static_cast<double>(values.size());

    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t n = sorted.size();
    stats.median = (n % 2 == 1) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    stats.min = sorted.front();
    stats.max = sorted.back();

    if (n > 1) {
        double sq = 0.0;
        for (double v : values) {
            const double diff = v - stats.mean;
            sq += diff * diff;
        }
        stats.stdev = std::sqrt(sq / static_cast<double>(n - 1));
    }
    return stats;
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
            std::cerr << "Uso: maizvision_benchmark [--train N] [--test N] [--seed S] [--features F] [--reps R]\n";
            return 2;
        }
    }

    std::size_t trainSamples = maizvision::kDefaultTrainSamples;
    std::size_t testSamples = maizvision::kDefaultTestSamples;
    std::uint64_t seed = 42;
    int features = maizvision::kDefaultFeatureCount;
    int reps = 11;

    try {
        if (args.find("train") != args.end()) trainSamples = parseSize(args.at("train"), "train");
        if (args.find("test") != args.end()) testSamples = parseSize(args.at("test"), "test");
        if (args.find("seed") != args.end()) seed = parseUnsigned(args.at("seed"), "seed");
        if (args.find("features") != args.end()) {
            features = static_cast<int>(parseSize(args.at("features"), "features"));
        }
        if (args.find("reps") != args.end()) {
            const std::uint64_t parsed = parseUnsigned(args.at("reps"), "reps");
            if (parsed < 2 || parsed > 101) {
                std::cerr << "reps debe estar entre 2 y 101\n";
                return 2;
            }
            reps = static_cast<int>(parsed);
        }
    } catch (...) {
        return 2;
    }

    maizvision::SyntheticDataGenerator generator(seed, features, maizvision::kNumClasses);
    const maizvision::SyntheticSplit split = generator.generateSplit(trainSamples, testSamples);

    maizvision::CentroidClassifier classifier(features, maizvision::kNumClasses);
    classifier.train(split.train);

    std::vector<int> truths;
    truths.reserve(split.test.size());
    for (const auto& sample : split.test) {
        truths.push_back(sample.label);
    }

    std::vector<double> seqTimes;
    seqTimes.reserve(static_cast<std::size_t>(reps));
    std::vector<int> seqPred;
    for (int r = 0; r < reps; ++r) {
        const auto start = Clock::now();
        auto pred = classifier.predictBatch(split.test);
        const auto end = Clock::now();
        if (r == 0) seqPred = pred;
        seqTimes.push_back(toMilliseconds(start, end));
    }
    const Stats seqStats = summarize(seqTimes);
    const auto seqMetrics = maizvision::evaluatePredictions(seqPred, truths, maizvision::kNumClasses);

    std::cout << "BENCHMARK train=" << split.train.size() << " test=" << split.test.size()
              << " seed=" << seed << " features=" << features << " reps=" << reps << '\n';
    std::cout << "config=sequential mean=" << seqStats.mean << " median=" << seqStats.median
              << " stdev=" << seqStats.stdev << " min=" << seqStats.min << " max=" << seqStats.max
              << " accuracy=" << seqMetrics.accuracy << " equivalent=1\n";

    for (int threads : {1, 2, 4}) {
        std::vector<double> times;
        times.reserve(static_cast<std::size_t>(reps));
        std::vector<int> pred;
        int actualThreads = 1;
        for (int r = 0; r < reps; ++r) {
            const auto start = Clock::now();
            auto p = maizvision::predictBatchOpenMP(
                split.test, classifier.centroids(), features, maizvision::kNumClasses, threads,
                &actualThreads);
            const auto end = Clock::now();
            if (r == 0) pred = p;
            times.push_back(toMilliseconds(start, end));
        }
        const Stats stats = summarize(times);
        const auto metrics = maizvision::evaluatePredictions(pred, truths, maizvision::kNumClasses);
        const bool equivalent = (pred == seqPred);
        const double speedup = stats.median == 0.0 ? 0.0 : seqStats.median / stats.median;
        const double efficiency = threads == 0 ? 0.0 : speedup / static_cast<double>(threads);

        std::cout << "config=openmp_" << threads
                  << " requested_threads=" << threads << " actual_threads=" << actualThreads
                  << " mean=" << stats.mean << " median=" << stats.median << " stdev=" << stats.stdev
                  << " min=" << stats.min << " max=" << stats.max << " speedup=" << speedup
                  << " efficiency=" << efficiency << " accuracy=" << metrics.accuracy
                  << " equivalent=" << (equivalent ? 1 : 0) << '\n';
    }

    return 0;
}
