#pragma once

#include <vector>

#include "core/dataset.hpp"

namespace maizvision {

std::vector<int> classifyBlockHybrid(const double* features, std::size_t sampleCount,
                                    const std::vector<FeatureVector>& centroids, int featureCount,
                                    int numClasses, int requestedThreads, int* actualThreads = nullptr);

}  // namespace maizvision
