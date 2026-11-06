#include "core/centroid_classifier.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace maizvision {

double squaredEuclideanDistance(const FeatureVector& a, const FeatureVector& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("feature vectors must have the same size");
    }

    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

double euclideanDistance(const FeatureVector& a, const FeatureVector& b) {
    return std::sqrt(squaredEuclideanDistance(a, b));
}

CentroidClassifier::CentroidClassifier(int featureCount, int numClasses)
    : featureCount_(featureCount), numClasses_(numClasses) {
    if (featureCount <= 0) {
        throw std::invalid_argument("featureCount must be positive");
    }
    if (numClasses <= 0) {
        throw std::invalid_argument("numClasses must be positive");
    }

    centroids_.assign(static_cast<std::size_t>(numClasses_),
                      FeatureVector(static_cast<std::size_t>(featureCount_), 0.0));
}

void CentroidClassifier::train(const Dataset& trainingData) {
    std::vector<FeatureVector> sums(static_cast<std::size_t>(numClasses_),
                                    FeatureVector(static_cast<std::size_t>(featureCount_), 0.0));
    std::vector<std::size_t> counts(static_cast<std::size_t>(numClasses_), 0);

    for (const Sample& sample : trainingData) {
        if (sample.label < 0 || sample.label >= numClasses_) {
            throw std::invalid_argument("sample label out of range");
        }
        if (sample.features.size() != static_cast<std::size_t>(featureCount_)) {
            throw std::invalid_argument("sample has unexpected feature count");
        }

        FeatureVector& sum = sums[static_cast<std::size_t>(sample.label)];
        for (int j = 0; j < featureCount_; ++j) {
            sum[static_cast<std::size_t>(j)] += sample.features[static_cast<std::size_t>(j)];
        }
        counts[static_cast<std::size_t>(sample.label)]++;
    }

    for (int c = 0; c < numClasses_; ++c) {
        FeatureVector& centroid = centroids_[static_cast<std::size_t>(c)];
        const std::size_t count = counts[static_cast<std::size_t>(c)];
        if (count == 0) {
            std::fill(centroid.begin(), centroid.end(), 0.0);
            continue;
        }
        for (int j = 0; j < featureCount_; ++j) {
            centroid[static_cast<std::size_t>(j)] =
                sums[static_cast<std::size_t>(c)][static_cast<std::size_t>(j)] /
                static_cast<double>(count);
        }
    }
}

int CentroidClassifier::predict(const FeatureVector& sample) const {
    if (sample.size() != static_cast<std::size_t>(featureCount_)) {
        throw std::invalid_argument("sample has unexpected feature count");
    }

    double bestDistance = std::numeric_limits<double>::max();
    int bestClass = 0;

    for (int c = 0; c < numClasses_; ++c) {
        const double dist = squaredEuclideanDistance(sample, centroids_[static_cast<std::size_t>(c)]);
        if (dist < bestDistance) {
            bestDistance = dist;
            bestClass = c;
        }
    }

    return bestClass;
}

std::vector<int> CentroidClassifier::predictBatch(const Dataset& data) const {
    std::vector<int> predictions;
    predictions.reserve(data.size());
    for (const Sample& sample : data) {
        predictions.push_back(predict(sample.features));
    }
    return predictions;
}

}  // namespace maizvision
