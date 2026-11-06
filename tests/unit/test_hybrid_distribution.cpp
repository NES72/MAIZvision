#include <iostream>

#include "core/centroid_classifier.hpp"
#include "core/dataset.hpp"
#include "core/metrics.hpp"
#include "hybrid/centroid_classifier_hybrid.hpp"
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
    maizvision::SyntheticDataGenerator generator(42, maizvision::kDefaultFeatureCount,
                                                 maizvision::kNumClasses);
    const auto split = generator.generateSplit(20000, 4000);

    maizvision::CentroidClassifier classifier(maizvision::kDefaultFeatureCount, maizvision::kNumClasses);
    classifier.train(split.train);
    const auto sequential = classifier.predictBatch(split.test);

    std::vector<int> counts;
    std::vector<int> displacements;
    maizvision::computeBlockDistribution(split.test.size(), 3, counts, displacements);

    expect(counts[0] == 1334, "hybrid rank 0 count");
    expect(counts[1] == 1333, "hybrid rank 1 count");
    expect(counts[2] == 1333, "hybrid rank 2 count");

    std::vector<int> reconstructed(split.test.size(), -1);
    int usedThreads = 0;
    for (int rank = 0; rank < 3; ++rank) {
        const std::size_t start = static_cast<std::size_t>(displacements[rank]);
        const std::size_t count = static_cast<std::size_t>(counts[rank]);
        std::vector<double> flat(count * static_cast<std::size_t>(maizvision::kDefaultFeatureCount), 0.0);
        for (std::size_t i = 0; i < count; ++i) {
            for (int j = 0; j < maizvision::kDefaultFeatureCount; ++j) {
                flat[i * static_cast<std::size_t>(maizvision::kDefaultFeatureCount) + j] =
                    split.test[start + i].features[static_cast<std::size_t>(j)];
            }
        }
        const auto blockPred = maizvision::classifyBlockHybrid(
            flat.data(), count, classifier.centroids(), maizvision::kDefaultFeatureCount,
            maizvision::kNumClasses, 2, &usedThreads);
        expect(blockPred.size() == count, "hybrid block size");
        for (std::size_t i = 0; i < count; ++i) {
            reconstructed[start + i] = blockPred[i];
        }
    }

    expect(usedThreads >= 1, "hybrid threads reported");
    expect(reconstructed == sequential, "hybrid order equals sequential");

    std::vector<int> truths;
    truths.reserve(split.test.size());
    for (const auto& sample : split.test) {
        truths.push_back(sample.label);
    }
    const auto metrics = maizvision::evaluatePredictions(reconstructed, truths, maizvision::kNumClasses);
    expect(metrics.correct == 3996, "hybrid correctas");
    expect(metrics.incorrect == 4, "hybrid incorrectas");

    const auto odd = generator.generate(1007);
    std::vector<double> oddFlat(odd.size() * static_cast<std::size_t>(maizvision::kDefaultFeatureCount), 0.0);
    for (std::size_t i = 0; i < odd.size(); ++i) {
        for (int j = 0; j < maizvision::kDefaultFeatureCount; ++j) {
            oddFlat[i * static_cast<std::size_t>(maizvision::kDefaultFeatureCount) + j] =
                odd[i].features[static_cast<std::size_t>(j)];
        }
    }
    const auto oddSeq = classifier.predictBatch(odd);
    const auto oddHybrid = maizvision::classifyBlockHybrid(
        oddFlat.data(), odd.size(), classifier.centroids(), maizvision::kDefaultFeatureCount,
        maizvision::kNumClasses, 2);
    expect(oddSeq == oddHybrid, "hybrid odd samples");

    const auto emptyPred = maizvision::classifyBlockHybrid(
        nullptr, 0, classifier.centroids(), maizvision::kDefaultFeatureCount,
        maizvision::kNumClasses, 2);
    expect(emptyPred.empty(), "hybrid empty block");

    return finish("test_hybrid_distribution");
}
