#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maizvision {

inline constexpr int kNumClasses = 5;
inline constexpr int kDefaultFeatureCount = 32;
inline constexpr std::size_t kDefaultTrainSamples = 20000;
inline constexpr std::size_t kDefaultTestSamples = 4000;

inline const std::array<std::string, kNumClasses> kClassNames = {
    "roya común",
    "mancha gris",
    "hoja saludable",
    "tizón foliar",
    "virus del rayado del maíz",
};

using FeatureVector = std::vector<double>;

struct Sample {
    int label = -1;
    FeatureVector features;
};

using Dataset = std::vector<Sample>;

struct SyntheticSplit {
    Dataset train;
    Dataset test;
};

class SyntheticDataGenerator {
public:
    SyntheticDataGenerator(std::uint64_t seed, int featureCount = kDefaultFeatureCount,
                           int numClasses = kNumClasses);

    Dataset generate(std::size_t numSamples) const;
    SyntheticSplit generateSplit(std::size_t trainSamples, std::size_t testSamples) const;

    int featureCount() const { return featureCount_; }
    int numClasses() const { return numClasses_; }
    std::uint64_t seed() const { return seed_; }

private:
    FeatureVector makePrototype(int classId) const;

    std::uint64_t seed_;
    int featureCount_;
    int numClasses_;
    std::vector<FeatureVector> prototypes_;
};

}  // namespace maizvision
