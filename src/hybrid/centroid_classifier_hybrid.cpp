#include "hybrid/centroid_classifier_hybrid.hpp"

#include <omp.h>

#include <limits>
#include <stdexcept>

#include "core/centroid_classifier.hpp"

namespace maizvision {

std::vector<int> classifyBlockHybrid(const double* features, std::size_t sampleCount,
                                    const std::vector<FeatureVector>& centroids, int featureCount,
                                    int numClasses, int requestedThreads, int* actualThreads) {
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
    if (sampleCount > 0 && features == nullptr) {
        throw std::invalid_argument("features must not be null when sampleCount is positive");
    }

    std::vector<int> predictions(sampleCount, -1);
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
    for (std::size_t i = 0; i < sampleCount; ++i) {
        const double* row = features + i * static_cast<std::size_t>(featureCount);

        double bestDistance = std::numeric_limits<double>::max();
        int bestClass = 0;
        for (int c = 0; c < numClasses; ++c) {
            const FeatureVector& centroid = centroids[static_cast<std::size_t>(c)];
            double dist = 0.0;
            for (int j = 0; j < featureCount; ++j) {
                const double diff =
                    row[static_cast<std::size_t>(j)] - centroid[static_cast<std::size_t>(j)];
                dist += diff * diff;
            }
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
