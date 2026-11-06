#include "core/metrics.hpp"

#include <stdexcept>

namespace maizvision {

ClassificationMetrics evaluatePredictions(const std::vector<int>& predictions,
                                          const std::vector<int>& truths,
                                          int numClasses) {
    if (numClasses <= 0) {
        throw std::invalid_argument("numClasses must be positive");
    }
    if (predictions.size() != truths.size()) {
        throw std::invalid_argument("predictions and truths must have the same size");
    }

    ClassificationMetrics metrics;
    metrics.total = static_cast<int>(truths.size());
    metrics.confusionMatrix.assign(static_cast<std::size_t>(numClasses),
                                   std::vector<int>(static_cast<std::size_t>(numClasses), 0));
    metrics.precision.assign(static_cast<std::size_t>(numClasses), 0.0);
    metrics.recall.assign(static_cast<std::size_t>(numClasses), 0.0);
    metrics.f1Score.assign(static_cast<std::size_t>(numClasses), 0.0);

    for (std::size_t i = 0; i < truths.size(); ++i) {
        const int truth = truths[i];
        const int predicted = predictions[i];
        if (truth < 0 || truth >= numClasses || predicted < 0 || predicted >= numClasses) {
            throw std::invalid_argument("label out of range");
        }
        metrics.confusionMatrix[static_cast<std::size_t>(truth)][static_cast<std::size_t>(predicted)]++;
        if (truth == predicted) {
            metrics.correct++;
        }
    }

    metrics.incorrect = metrics.total - metrics.correct;
    metrics.accuracy = metrics.total == 0
                           ? 0.0
                           : static_cast<double>(metrics.correct) / static_cast<double>(metrics.total);

    for (int c = 0; c < numClasses; ++c) {
        const std::size_t uc = static_cast<std::size_t>(c);
        const int tp = metrics.confusionMatrix[uc][uc];

        int rowSum = 0;
        int colSum = 0;
        for (int j = 0; j < numClasses; ++j) {
            const std::size_t uj = static_cast<std::size_t>(j);
            rowSum += metrics.confusionMatrix[uc][uj];
            colSum += metrics.confusionMatrix[uj][uc];
        }

        const int fn = rowSum - tp;
        const int fp = colSum - tp;

        const double precision = (tp + fp) == 0 ? 0.0 : static_cast<double>(tp) / static_cast<double>(tp + fp);
        const double recall = (tp + fn) == 0 ? 0.0 : static_cast<double>(tp) / static_cast<double>(tp + fn);
        const double f1 = (precision + recall) == 0.0
                              ? 0.0
                              : 2.0 * precision * recall / (precision + recall);

        metrics.precision[uc] = precision;
        metrics.recall[uc] = recall;
        metrics.f1Score[uc] = f1;
    }

    return metrics;
}

}  // namespace maizvision
