#pragma once

#include <vector>

#include "core/dataset.hpp"

namespace maizvision {

void computeBlockDistribution(std::size_t totalSamples, int numProcesses,
                              std::vector<int>& counts, std::vector<int>& displacements);

std::vector<int> classifyBlock(const double* features, std::size_t sampleCount,
                               const std::vector<FeatureVector>& centroids, int featureCount,
                               int numClasses);

}  // namespace maizvision
