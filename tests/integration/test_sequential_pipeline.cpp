#include <cmath>
#include <iostream>
#include <set>

#include "core/centroid_classifier.hpp"
#include "core/dataset.hpp"
#include "core/metrics.hpp"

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
    maizvision::SyntheticDataGenerator generator(11, maizvision::kDefaultFeatureCount,
                                                 maizvision::kNumClasses);
    const auto split = generator.generateSplit(1000, 200);
    const auto repeated = generator.generateSplit(1000, 200);

    expect(split.train.size() == 1000, "integration train size");
    expect(split.test.size() == 200, "integration test size");

    bool trainSame = split.train.size() == repeated.train.size();
    if (trainSame) {
        for (std::size_t i = 0; i < split.train.size(); ++i) {
            if (split.train[i].label != repeated.train[i].label ||
                split.train[i].features != repeated.train[i].features) {
                trainSame = false;
                break;
            }
        }
    }
    expect(trainSame, "integration train determinism");

    std::set<int> trainClasses;
    std::set<int> testClasses;
    for (const auto& sample : split.train) trainClasses.insert(sample.label);
    for (const auto& sample : split.test) testClasses.insert(sample.label);
    expect(trainClasses.size() == static_cast<std::size_t>(maizvision::kNumClasses), "train classes");
    expect(testClasses.size() == static_cast<std::size_t>(maizvision::kNumClasses), "test classes");

    maizvision::CentroidClassifier classifier(maizvision::kDefaultFeatureCount, maizvision::kNumClasses);
    classifier.train(split.train);
    const auto predictions = classifier.predictBatch(split.test);

    std::vector<int> truths;
    truths.reserve(split.test.size());
    for (const auto& sample : split.test) {
        truths.push_back(sample.label);
    }

    const auto metrics = maizvision::evaluatePredictions(predictions, truths, maizvision::kNumClasses);
    expect(metrics.total == 200, "integration total");
    expect(metrics.correct + metrics.incorrect == metrics.total, "integration correct+incorrect");
    expect(metrics.accuracy >= 0.0 && metrics.accuracy <= 1.0, "integration accuracy range");
    expect(metrics.confusionMatrix.size() == static_cast<std::size_t>(maizvision::kNumClasses),
           "integration confusion rows");
    for (const auto& row : metrics.confusionMatrix) {
        expect(row.size() == static_cast<std::size_t>(maizvision::kNumClasses), "integration confusion cols");
    }
    expect(!std::isnan(metrics.accuracy), "integration accuracy not NaN");

    maizvision::CentroidClassifier repeatedClassifier(maizvision::kDefaultFeatureCount,
                                                      maizvision::kNumClasses);
    repeatedClassifier.train(repeated.train);
    const auto repeatedPredictions = repeatedClassifier.predictBatch(repeated.test);
    expect(predictions == repeatedPredictions, "integration deterministic predictions");

    return finish("test_sequential_pipeline");
}
