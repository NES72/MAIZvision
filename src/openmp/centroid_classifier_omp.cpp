#include "openmp/centroid_classifier_omp.hpp"

#include <omp.h>

#include <limits>
#include <stdexcept>

#include "core/centroid_classifier.hpp"

namespace maizvision {

std::vector<int> predictBatchOpenMP(const Dataset& data,
                                    const std::vector<FeatureVector>& centroids,
                                    int featureCount,
                                    int numClasses,
                                    int requestedThreads,
                                    int* actualThreads) {
    if (requestedThreads <= 0) {
        throw std::invalid_argument("requestedThreads must be positive");
    }
    if (featureCount <= 0) {
        throw std::invalid_argument("featureCount must be positive");
    }
    if (numClasses <= 0) {
        throw std::invalid_argument("numClasses must be positive");
    }
    if (centroids.size() != static_cast<std::size_t>(numClasses)) {
        throw std::invalid_argument("centroids size must match numClasses");
    }
    for (const auto& centroid : centroids) {
        if (centroid.size() != static_cast<std::size_t>(featureCount)) {
            throw std::invalid_argument("centroid has unexpected feature count");
        }
    }

    std::vector<int> predictions(data.size(), -1);
    int threadsUsed = 1;

#pragma omp parallel num_threads(requestedThreads)
    {
        if (actualThreads != nullptr) {
#pragma omp critical
            {
                threadsUsed = omp_get_num_threads();
            }
        }
    }

#pragma omp parallel for schedule(static) num_threads(requestedThreads)
    for (std::size_t i = 0; i < data.size(); ++i) {
        const Sample& sample = data[i];
        if (sample.features.size() != static_cast<std::size_t>(featureCount)) {
            throw std::invalid_argument("sample has unexpected feature count");
        }

        double bestDistance = std::numeric_limits<double>::max();
        int bestClass = 0;
        for (int c = 0; c < numClasses; ++c) {
            const double dist = squaredEuclideanDistance(
                sample.features, centroids[static_cast<std::size_t>(c)]);
            if (dist < bestDistance) {
                bestDistance = dist;
                bestClass = c;
            }
        }
        predictions[i] = bestClass;
    }

    if (actualThreads != nullptr) {
        *actualThreads = threadsUsed;
    }

    return predictions;
}

}  // namespace maizvision
