#include "mpi/centroid_classifier_mpi.hpp"

#include <limits>
#include <stdexcept>

#include "core/centroid_classifier.hpp"

namespace maizvision {

void computeBlockDistribution(std::size_t totalSamples, int numProcesses,
                              std::vector<int>& counts, std::vector<int>& displacements) {
    if (numProcesses <= 0) {
        throw std::invalid_argument("numProcesses must be positive");
    }

    counts.assign(static_cast<std::size_t>(numProcesses), 0);
    displacements.assign(static_cast<std::size_t>(numProcesses), 0);

    const std::size_t base = totalSamples / static_cast<std::size_t>(numProcesses);
    const std::size_t remainder = totalSamples % static_cast<std::size_t>(numProcesses);

    std::size_t offset = 0;
    for (int r = 0; r < numProcesses; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        counts[ur] = static_cast<int>(base + (ur < remainder ? 1 : 0));
        displacements[ur] = static_cast<int>(offset);
        offset += static_cast<std::size_t>(counts[ur]);
    }
}

std::vector<int> classifyBlock(const double* features, std::size_t sampleCount,
                               const std::vector<FeatureVector>& centroids, int featureCount,
                               int numClasses) {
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
    return predictions;
}

}  // namespace maizvision
