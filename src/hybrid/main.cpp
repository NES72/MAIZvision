#include <mpi.h>

#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/centroid_classifier.hpp"
#include "core/dataset.hpp"
#include "core/metrics.hpp"
#include "hybrid/centroid_classifier_hybrid.hpp"
#include "mpi/centroid_classifier_mpi.hpp"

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
    int rc = MPI_Init(&argc, &argv);
    if (rc != MPI_SUCCESS) {
        return 1;
    }

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::unordered_map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--", 0) == 0 && i + 1 < argc) {
            args[arg.substr(2)] = argv[++i];
        } else {
            if (rank == 0) {
                std::cerr << "Uso: maizvision_hybrid [--train N] [--test N] [--seed S] [--features F] [--threads T]\n";
            }
            MPI_Abort(MPI_COMM_WORLD, 2);
            return 2;
        }
    }

    std::size_t trainSamples = maizvision::kDefaultTrainSamples;
    std::size_t testSamples = maizvision::kDefaultTestSamples;
    std::uint64_t seed = 42;
    int features = maizvision::kDefaultFeatureCount;
    int threads = 1;

    try {
        if (args.find("train") != args.end()) trainSamples = parseSize(args.at("train"), "train");
        if (args.find("test") != args.end()) testSamples = parseSize(args.at("test"), "test");
        if (args.find("seed") != args.end()) seed = parseUnsigned(args.at("seed"), "seed");
        if (args.find("features") != args.end()) {
            features = static_cast<int>(parseSize(args.at("features"), "features"));
        }
        if (args.find("threads") != args.end()) {
            const std::uint64_t parsed = parseUnsigned(args.at("threads"), "threads");
            if (parsed == 0 || parsed > 64) {
                std::cerr << "threads debe estar entre 1 y 64\n";
                MPI_Abort(MPI_COMM_WORLD, 2);
                return 2;
            }
            threads = static_cast<int>(parsed);
        }
    } catch (...) {
        MPI_Abort(MPI_COMM_WORLD, 2);
        return 2;
    }

    const int numClasses = maizvision::kNumClasses;
    const int headerSize = 2;

    const auto totalStart = Clock::now();
    const auto generationStart = Clock::now();

    std::vector<double> centroidsFlat;
    std::vector<double> testFeatures;
    std::vector<int> testLabels;

    if (rank == 0) {
        maizvision::SyntheticDataGenerator generator(seed, features, numClasses);
        const auto split = generator.generateSplit(trainSamples, testSamples);

        maizvision::CentroidClassifier classifier(features, numClasses);
        classifier.train(split.train);

        centroidsFlat.reserve(static_cast<std::size_t>(numClasses * features));
        for (const auto& centroid : classifier.centroids()) {
            centroidsFlat.insert(centroidsFlat.end(), centroid.begin(), centroid.end());
        }

        testFeatures.reserve(split.test.size() * static_cast<std::size_t>(features));
        testLabels.reserve(split.test.size());
        for (const auto& sample : split.test) {
            testFeatures.insert(testFeatures.end(), sample.features.begin(), sample.features.end());
            testLabels.push_back(sample.label);
        }
    }

    const auto generationEnd = Clock::now();

    int header[headerSize] = {features, numClasses};
    MPI_Bcast(header, headerSize, MPI_INT, 0, MPI_COMM_WORLD);
    const int recvFeatures = header[0];
    const int recvNumClasses = header[1];

    std::vector<double> recvCentroids(
        static_cast<std::size_t>(recvNumClasses * recvFeatures), 0.0);
    if (rank == 0) {
        recvCentroids = centroidsFlat;
    }
    MPI_Bcast(recvCentroids.data(), static_cast<int>(recvCentroids.size()), MPI_DOUBLE, 0,
              MPI_COMM_WORLD);

    std::vector<maizvision::FeatureVector> centroids(static_cast<std::size_t>(recvNumClasses));
    for (int c = 0; c < recvNumClasses; ++c) {
        centroids[static_cast<std::size_t>(c)].assign(
            recvCentroids.begin() + static_cast<std::size_t>(c * recvFeatures),
            recvCentroids.begin() + static_cast<std::size_t>((c + 1) * recvFeatures));
    }

    std::vector<int> counts;
    std::vector<int> displacements;
    maizvision::computeBlockDistribution(testSamples, size, counts, displacements);

    std::vector<int> scatterCounts;
    std::vector<int> scatterDispls;
    scatterCounts.reserve(static_cast<std::size_t>(size));
    scatterDispls.reserve(static_cast<std::size_t>(size));
    for (int r = 0; r < size; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        scatterCounts.push_back(counts[ur] * recvFeatures);
        scatterDispls.push_back(displacements[ur] * recvFeatures);
    }

    const int myCount = scatterCounts[static_cast<std::size_t>(rank)];
    std::vector<double> myFeatures(static_cast<std::size_t>(myCount), 0.0);

    MPI_Barrier(MPI_COMM_WORLD);
    const auto distributeStart = MPI_Wtime();
    MPI_Scatterv(testFeatures.data(), scatterCounts.data(), scatterDispls.data(), MPI_DOUBLE,
                 myFeatures.data(), myCount, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    const auto distributeEnd = MPI_Wtime();

    MPI_Barrier(MPI_COMM_WORLD);
    const auto classifyStart = MPI_Wtime();
    int actualThreads = 1;
    const std::vector<int> myPredictions = maizvision::classifyBlockHybrid(
        myFeatures.data(), static_cast<std::size_t>(counts[rank]), centroids, recvFeatures,
        recvNumClasses, threads, &actualThreads);
    const auto classifyEnd = MPI_Wtime();
    const double myClassifyMs = (classifyEnd - classifyStart) * 1000.0;
    double maxClassifyMs = myClassifyMs;
    int maxThreads = actualThreads;
    MPI_Reduce(&myClassifyMs, &maxClassifyMs, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&actualThreads, &maxThreads, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);

    std::vector<int> predictions(testSamples, -1);
    MPI_Barrier(MPI_COMM_WORLD);
    const auto gatherStart = MPI_Wtime();
    MPI_Gatherv(myPredictions.data(), counts[rank], MPI_INT, predictions.data(), counts.data(),
                displacements.data(), MPI_INT, 0, MPI_COMM_WORLD);
    const auto gatherEnd = MPI_Wtime();
    const double distributedMs = (gatherEnd - distributeStart) * 1000.0;

    const auto totalEnd = Clock::now();

    if (rank == 0) {
        const auto metrics = maizvision::evaluatePredictions(predictions, testLabels, numClasses);

        std::cout << "MaizVision — baseline híbrido MPI+OpenMP Nearest Centroid\n";
        std::cout << "ranks=" << size << " seed=" << seed << " train=" << trainSamples
                  << " test=" << testSamples << " features=" << features
                  << " classes=" << numClasses << " requested_threads=" << threads
                  << " actual_threads=" << maxThreads << '\n';
        std::cout << "Rank 0 -> master\n";
        std::cout << "Rank 1 -> worker1\n";
        std::cout << "Rank 2 -> worker2\n";
        std::cout << "generation_ms=" << toMilliseconds(generationStart, generationEnd) << '\n';
        std::cout << "distribution_ms=" << (distributeEnd - distributeStart) * 1000.0 << '\n';
        std::cout << "classification_ms=" << (classifyEnd - classifyStart) * 1000.0 << '\n';
        std::cout << "max_classification_ms=" << maxClassifyMs << '\n';
        std::cout << "gather_ms=" << (gatherEnd - gatherStart) * 1000.0 << '\n';
        std::cout << "distributed_ms=" << distributedMs << '\n';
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
        for (int c = 0; c < numClasses; ++c) {
            const std::size_t uc = static_cast<std::size_t>(c);
            std::cout << c << ' ' << maizvision::kClassNames[uc] << " precision=" << metrics.precision[uc]
                      << " recall=" << metrics.recall[uc] << " f1=" << metrics.f1Score[uc] << '\n';
        }
    }

    MPI_Finalize();
    return 0;
}
