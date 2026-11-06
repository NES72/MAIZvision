#include "core/dataset.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

namespace maizvision {

SyntheticDataGenerator::SyntheticDataGenerator(std::uint64_t seed, int featureCount, int numClasses)
    : seed_(seed), featureCount_(featureCount), numClasses_(numClasses) {
    if (featureCount <= 0) {
        throw std::invalid_argument("featureCount must be positive");
    }
    if (numClasses <= 0) {
        throw std::invalid_argument("numClasses must be positive");
    }

    prototypes_.reserve(static_cast<std::size_t>(numClasses_));
    for (int classId = 0; classId < numClasses_; ++classId) {
        prototypes_.push_back(makePrototype(classId));
    }
}

FeatureVector SyntheticDataGenerator::makePrototype(int classId) const {
    FeatureVector prototype;
    prototype.reserve(static_cast<std::size_t>(featureCount_));

    for (int i = 0; i < featureCount_; ++i) {
        const double base = 1.5 * std::sin(0.7 * (classId + 1) + 0.31 * i) +
                            0.9 * std::cos(0.13 * i + 0.11 * classId);
        const double block = ((i % 8) == (classId % 8)) ? 0.8 : 0.0;
        const double drift = 0.2 * ((classId + i) % 3);
        prototype.push_back(base + block + drift);
    }

    return prototype;
}

Dataset SyntheticDataGenerator::generate(std::size_t numSamples) const {
    std::mt19937_64 rng(seed_);
    std::normal_distribution<double> noise(0.0, 0.75);

    Dataset dataset;
    dataset.reserve(numSamples);

    for (std::size_t i = 0; i < numSamples; ++i) {
        const int label = static_cast<int>(i % static_cast<std::size_t>(numClasses_));
        Sample sample;
        sample.label = label;
        sample.features.reserve(static_cast<std::size_t>(featureCount_));

        const FeatureVector& prototype = prototypes_[static_cast<std::size_t>(label)];
        for (int j = 0; j < featureCount_; ++j) {
            sample.features.push_back(prototype[static_cast<std::size_t>(j)] + noise(rng));
        }

        dataset.push_back(std::move(sample));
    }

    return dataset;
}

SyntheticSplit SyntheticDataGenerator::generateSplit(std::size_t trainSamples,
                                                      std::size_t testSamples) const {
    constexpr std::uint64_t kTestSeedOffset = 0x9e3779b97f4a7c15ULL;

    SyntheticDataGenerator trainGenerator(seed_, featureCount_, numClasses_);
    SyntheticDataGenerator testGenerator(seed_ + kTestSeedOffset, featureCount_, numClasses_);

    SyntheticSplit split;
    split.train = trainGenerator.generate(trainSamples);
    split.test = testGenerator.generate(testSamples);
    return split;
}

}  // namespace maizvision
