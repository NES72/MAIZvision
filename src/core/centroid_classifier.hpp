#pragma once

#include <vector>

#include "core/dataset.hpp"

namespace maizvision {

double euclideanDistance(const FeatureVector& a, const FeatureVector& b);
double squaredEuclideanDistance(const FeatureVector& a, const FeatureVector& b);

class CentroidClassifier {
public:
    CentroidClassifier(int featureCount, int numClasses);

    void train(const Dataset& trainingData);
    int predict(const FeatureVector& sample) const;
    std::vector<int> predictBatch(const Dataset& data) const;

    const std::vector<FeatureVector>& centroids() const { return centroids_; }
    int featureCount() const { return featureCount_; }
    int numClasses() const { return numClasses_; }

private:
    int featureCount_;
    int numClasses_;
    std::vector<FeatureVector> centroids_;
};

}  // namespace maizvision
