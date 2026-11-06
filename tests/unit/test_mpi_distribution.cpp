#include <iostream>

#include "core/centroid_classifier.hpp"
#include "core/dataset.hpp"
#include "core/metrics.hpp"
#include "mpi/centroid_classifier_mpi.hpp"

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

int finish(const char* name) {
    if (failures == 0) {
        std::cout << "PASS: " << name << '\n';
        return 0;
    }
    std::cerr << "FAIL: " << name << " (" << failures << " checks)\n";
    return 1;
}

}  // namespace

int main() {
    std::vector<int> counts;
    std::vector<int> displacements;

    maizvision::computeBlockDistribution(4000, 3, counts, displacements);
    expect(counts.size() == 3, "counts size");
    expect(displacements.size() == 3, "displacements size");
    expect(counts[0] == 1334, "rank 0 count 4000");
    expect(counts[1] == 1333, "rank 1 count 4000");
    expect(counts[2] == 1333, "rank 2 count 4000");
    expect(displacements[0] == 0, "rank 0 displacement 4000");
    expect(displacements[1] == 1334, "rank 1 displacement 4000");
    expect(displacements[2] == 2667, "rank 2 displacement 4000");

    maizvision::computeBlockDistribution(1007, 3, counts, displacements);
    expect(counts[0] == 336, "rank 0 count 1007");
    expect(counts[1] == 336, "rank 1 count 1007");
    expect(counts[2] == 335, "rank 2 count 1007");
    expect(displacements[0] == 0, "rank 0 displacement 1007");
    expect(displacements[1] == 336, "rank 1 displacement 1007");
    expect(displacements[2] == 672, "rank 2 displacement 1007");

    maizvision::computeBlockDistribution(2, 3, counts, displacements);
    expect(counts[0] == 1, "rank 0 count with fewer samples");
    expect(counts[1] == 1, "rank 1 count with fewer samples");
    expect(counts[2] == 0, "rank 2 count with fewer samples");
    expect(displacements[2] == 2, "rank 2 displacement with fewer samples");

    maizvision::SyntheticDataGenerator generator(42, maizvision::kDefaultFeatureCount,
                                                 maizvision::kNumClasses);
    const auto split = generator.generateSplit(20000, 4000);

    maizvision::CentroidClassifier classifier(maizvision::kDefaultFeatureCount, maizvision::kNumClasses);
    classifier.train(split.train);
    const auto sequential = classifier.predictBatch(split.test);

    maizvision::computeBlockDistribution(split.test.size(), 3, counts, displacements);

    std::vector<int> reconstructed(split.test.size(), -1);
    for (int rank = 0; rank < 3; ++rank) {
        const std::size_t start = static_cast<std::size_t>(displacements[rank]);
        const std::size_t count = static_cast<std::size_t>(counts[rank]);
        std::vector<maizvision::FeatureVector> blockFeatures;
        blockFeatures.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            blockFeatures.push_back(split.test[start + i].features);
        }
        std::vector<double> flat(count * static_cast<std::size_t>(maizvision::kDefaultFeatureCount), 0.0);
        for (std::size_t i = 0; i < count; ++i) {
            for (int j = 0; j < maizvision::kDefaultFeatureCount; ++j) {
                flat[i * static_cast<std::size_t>(maizvision::kDefaultFeatureCount) + j] =
                    blockFeatures[i][static_cast<std::size_t>(j)];
            }
        }
        const auto blockPred = maizvision::classifyBlock(
            flat.data(), count, classifier.centroids(), maizvision::kDefaultFeatureCount,
            maizvision::kNumClasses);
        expect(blockPred.size() == count, "block prediction size");
        for (std::size_t i = 0; i < count; ++i) {
            reconstructed[start + i] = blockPred[i];
        }
    }

    expect(reconstructed == sequential, "reconstructed order equals sequential");

    std::vector<int> truths;
    truths.reserve(split.test.size());
    for (const auto& sample : split.test) {
        truths.push_back(sample.label);
    }
    const auto metrics = maizvision::evaluatePredictions(reconstructed, truths, maizvision::kNumClasses);
    expect(metrics.correct == 3996, "MPI block correctas");
    expect(metrics.incorrect == 4, "MPI block incorrectas");

    const maizvision::Dataset empty;
    const auto emptyPred = maizvision::classifyBlock(nullptr, 0, classifier.centroids(),
                                                     maizvision::kDefaultFeatureCount,
                                                     maizvision::kNumClasses);
    expect(emptyPred.empty(), "empty block");
    (void)empty;

    bool threw = false;
    try {
        maizvision::computeBlockDistribution(10, 0, counts, displacements);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "zero processes rejected");

    return finish("test_mpi_distribution");
}
