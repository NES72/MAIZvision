#include <cmath>
#include <iostream>

#include "core/centroid_classifier.hpp"

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

bool nearlyEqual(double a, double b) {
    return std::abs(a - b) < 1e-9;
}

int finish(const char* name) {
    if (failures == 0) {
        std::cout << "PASS: " << name << '\n';
        return 0;
    }
    std::cerr << "FAIL: " << name << " (" << failures << " checks)\n";
    return 1;
}

}  // namespace

int main() {
    expect(nearlyEqual(maizvision::euclideanDistance({0.0, 0.0}, {3.0, 4.0}), 5.0),
           "euclidean distance");

    maizvision::Dataset training;
    training.push_back({0, {0.0, 0.0}});
    training.push_back({0, {0.0, 2.0}});
    training.push_back({1, {10.0, 0.0}});
    training.push_back({1, {10.0, 2.0}});

    maizvision::CentroidClassifier classifier(2, 2);
    classifier.train(training);

    const auto& centroids = classifier.centroids();
    expect(centroids.size() == 2, "centroid count");
    expect(centroids[0].size() == 2, "centroid 0 width");
    expect(centroids[1].size() == 2, "centroid 1 width");
    expect(nearlyEqual(centroids[0][0], 0.0), "centroid 0 x");
    expect(nearlyEqual(centroids[0][1], 1.0), "centroid 0 y");
    expect(nearlyEqual(centroids[1][0], 10.0), "centroid 1 x");
    expect(nearlyEqual(centroids[1][1], 1.0), "centroid 1 y");

    expect(classifier.predict(centroids[0]) == 0, "sample at centroid 0");
    expect(classifier.predict(centroids[1]) == 1, "sample at centroid 1");

    maizvision::Dataset tieTraining;
    tieTraining.push_back({0, {0.0}});
    tieTraining.push_back({1, {2.0}});
    maizvision::CentroidClassifier tieClassifier(1, 2);
    tieClassifier.train(tieTraining);
    expect(tieClassifier.predict({1.0}) == 0, "tie chooses lowest class index");

    return finish("test_centroid_classifier");
}
