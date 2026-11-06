#pragma once

#include <vector>

#include "core/dataset.hpp"

namespace maizvision {

using ConfusionMatrix = std::vector<std::vector<int>>;

struct ClassificationMetrics {
    int total = 0;
    int correct = 0;
    int incorrect = 0;
    double accuracy = 0.0;
    ConfusionMatrix confusionMatrix;
    std::vector<double> precision;
    std::vector<double> recall;
    std::vector<double> f1Score;
};

ClassificationMetrics evaluatePredictions(const std::vector<int>& predictions,
                                          const std::vector<int>& truths,
                                          int numClasses = kNumClasses);

}  // namespace maizvision
