#pragma once

#include <vector>

#include "core/dataset.hpp"

namespace maizvision {

std::vector<int> predictBatchOpenMP(const Dataset& data,
                                    const std::vector<FeatureVector>& centroids,
                                    int featureCount,
                                    int numClasses,
                                    int requestedThreads,
                                    int* actualThreads = nullptr);

}  // namespace maizvision
