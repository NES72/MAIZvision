#include <cmath>
#include <iostream>

#include "core/metrics.hpp"

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

bool nearlyEqual(double a, double b) {
    return std::abs(a - b) < 1e-12;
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
    const std::vector<int> truths = {0, 0, 1, 1, 2, 2, 3};
    const std::vector<int> predictions = {0, 1, 1, 2, 2, 3, 3};
    const auto metrics = maizvision::evaluatePredictions(predictions, truths, maizvision::kNumClasses);

    expect(metrics.total == 7, "total");
    expect(metrics.correct == 4, "correct");
    expect(metrics.incorrect == 3, "incorrect");
    expect(nearlyEqual(metrics.accuracy, 4.0 / 7.0), "accuracy");
    expect(metrics.confusionMatrix.size() == static_cast<std::size_t>(maizvision::kNumClasses),
           "confusion rows");
    for (const auto& row : metrics.confusionMatrix) {
        expect(row.size() == static_cast<std::size_t>(maizvision::kNumClasses), "confusion cols");
    }
    expect(metrics.confusionMatrix[0][0] == 1, "cm 0->0");
    expect(metrics.confusionMatrix[0][1] == 1, "cm 0->1");
    expect(metrics.confusionMatrix[3][3] == 1, "cm 3->3");
    expect(metrics.precision.size() == static_cast<std::size_t>(maizvision::kNumClasses), "precision size");
    expect(metrics.recall.size() == static_cast<std::size_t>(maizvision::kNumClasses), "recall size");
    expect(metrics.f1Score.size() == static_cast<std::size_t>(maizvision::kNumClasses), "f1 size");
    expect(!std::isnan(metrics.precision[4]), "precision class 4 not NaN");
    expect(!std::isnan(metrics.recall[4]), "recall class 4 not NaN");
    expect(!std::isnan(metrics.f1Score[4]), "f1 class 4 not NaN");
    expect(nearlyEqual(metrics.precision[4], 0.0), "precision class 4 zero support");
    expect(nearlyEqual(metrics.recall[4], 0.0), "recall class 4 zero support");
    expect(nearlyEqual(metrics.f1Score[4], 0.0), "f1 class 4 zero support");

    const std::vector<int> perfectTruths = {0, 1, 2, 3, 4};
    const auto perfect = maizvision::evaluatePredictions(perfectTruths, perfectTruths, maizvision::kNumClasses);
    expect(nearlyEqual(perfect.accuracy, 1.0), "perfect accuracy");
    for (int c = 0; c < maizvision::kNumClasses; ++c) {
        const std::size_t uc = static_cast<std::size_t>(c);
        expect(nearlyEqual(perfect.precision[uc], 1.0), "perfect precision");
        expect(nearlyEqual(perfect.recall[uc], 1.0), "perfect recall");
        expect(nearlyEqual(perfect.f1Score[uc], 1.0), "perfect f1");
    }

    bool threw = false;
    try {
        maizvision::evaluatePredictions(std::vector<int>{0}, std::vector<int>{0, 1}, maizvision::kNumClasses);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "mismatched sizes throw");

    return finish("test_metrics");
}
