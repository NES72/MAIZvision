#include <cmath>
#include <iostream>

#include "core/dataset.hpp"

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
    maizvision::SyntheticDataGenerator generator(123, maizvision::kDefaultFeatureCount,
                                                 maizvision::kNumClasses);
    const maizvision::SyntheticSplit split = generator.generateSplit(20000, 4000);
    const maizvision::SyntheticSplit same = generator.generateSplit(20000, 4000);

    expect(split.train.size() == 20000, "train size");
    expect(split.test.size() == 4000, "test size");

    bool trainDeterministic = split.train.size() == same.train.size();
    bool testDeterministic = split.test.size() == same.test.size();
    if (trainDeterministic) {
        for (std::size_t i = 0; i < split.train.size(); ++i) {
            if (split.train[i].label != same.train[i].label ||
                split.train[i].features != same.train[i].features) {
                trainDeterministic = false;
                break;
            }
        }
    }
    if (testDeterministic) {
        for (std::size_t i = 0; i < split.test.size(); ++i) {
            if (split.test[i].label != same.test[i].label ||
                split.test[i].features != same.test[i].features) {
                testDeterministic = false;
                break;
            }
        }
    }
    expect(trainDeterministic, "train determinism");
    expect(testDeterministic, "test determinism");

    int trainCounts[maizvision::kNumClasses] = {0};
    int testCounts[maizvision::kNumClasses] = {0};

    for (const auto& sample : split.train) {
        expect(sample.label >= 0 && sample.label < maizvision::kNumClasses, "train label range");
        expect(sample.features.size() == static_cast<std::size_t>(maizvision::kDefaultFeatureCount),
               "train feature count");
        if (sample.label >= 0 && sample.label < maizvision::kNumClasses) {
            trainCounts[sample.label]++;
        }
    }

    for (const auto& sample : split.test) {
        expect(sample.label >= 0 && sample.label < maizvision::kNumClasses, "test label range");
        expect(sample.features.size() == static_cast<std::size_t>(maizvision::kDefaultFeatureCount),
               "test feature count");
        if (sample.label >= 0 && sample.label < maizvision::kNumClasses) {
            testCounts[sample.label]++;
        }
    }

    for (int c = 0; c < maizvision::kNumClasses; ++c) {
        expect(trainCounts[c] == 4000, "train class balance");
        expect(testCounts[c] == 800, "test class balance");
    }

    maizvision::SyntheticDataGenerator otherGenerator(124, maizvision::kDefaultFeatureCount,
                                                      maizvision::kNumClasses);
    const auto other = otherGenerator.generate(100);
    const auto first = generator.generate(100);
    bool differs = other.size() == first.size();
    if (differs) {
        differs = false;
        for (std::size_t i = 0; i < other.size(); ++i) {
            if (other[i].label != first[i].label || other[i].features != first[i].features) {
                differs = true;
                break;
            }
        }
    }
    expect(differs, "different seeds produce different data");

    return finish("test_dataset");
}
