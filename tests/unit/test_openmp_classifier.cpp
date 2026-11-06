#include <cmath>
#include <iostream>

#include "core/centroid_classifier.hpp"
#include "core/dataset.hpp"
#include "core/metrics.hpp"
#include "openmp/centroid_classifier_omp.hpp"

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
    maizvision::SyntheticDataGenerator generator(42, maizvision::kDefaultFeatureCount,
                                                 maizvision::kNumClasses);
    const auto split = generator.generateSplit(20000, 4000);

    maizvision::CentroidClassifier classifier(maizvision::kDefaultFeatureCount, maizvision::kNumClasses);
    classifier.train(split.train);

    const auto sequential = classifier.predictBatch(split.test);
    const auto oneThread = maizvision::predictBatchOpenMP(
        split.test, classifier.centroids(), maizvision::kDefaultFeatureCount,
        maizvision::kNumClasses, 1);
    const auto twoThreads = maizvision::predictBatchOpenMP(
        split.test, classifier.centroids(), maizvision::kDefaultFeatureCount,
        maizvision::kNumClasses, 2);
    const auto fourThreads = maizvision::predictBatchOpenMP(
        split.test, classifier.centroids(), maizvision::kDefaultFeatureCount,
        maizvision::kNumClasses, 4);

    expect(oneThread == sequential, "OpenMP 1 hilo equivale a secuencial");
    expect(twoThreads == sequential, "OpenMP 2 hilos equivale a secuencial");
    expect(fourThreads == sequential, "OpenMP 4 hilos equivale a secuencial");

    std::vector<int> truths;
    truths.reserve(split.test.size());
    for (const auto& sample : split.test) {
        truths.push_back(sample.label);
    }

    const auto seqMetrics = maizvision::evaluatePredictions(sequential, truths, maizvision::kNumClasses);
    const auto ompMetrics = maizvision::evaluatePredictions(fourThreads, truths, maizvision::kNumClasses);

    expect(seqMetrics.confusionMatrix == ompMetrics.confusionMatrix, "matrices de confusión iguales");
    expect(nearlyEqual(seqMetrics.accuracy, ompMetrics.accuracy), "accuracy igual");
    expect(seqMetrics.correct == 3996, "correctas de referencia");
    expect(seqMetrics.incorrect == 4, "incorrectas de referencia");
    expect(nearlyEqual(seqMetrics.accuracy, 0.999), "accuracy de referencia");

    const maizvision::ConfusionMatrix expected = {
        {799, 1, 0, 0, 0},
        {0, 800, 0, 0, 0},
        {0, 0, 798, 2, 0},
        {0, 0, 0, 799, 1},
        {0, 0, 0, 0, 800},
    };
    expect(ompMetrics.confusionMatrix == expected, "matriz de referencia H2-2");

    const auto odd = generator.generate(1007);
    const auto oddSeq = classifier.predictBatch(odd);
    const auto oddOmp = maizvision::predictBatchOpenMP(
        odd, classifier.centroids(), maizvision::kDefaultFeatureCount, maizvision::kNumClasses, 4);
    expect(oddSeq == oddOmp, "muestras no divisibles por hilos");

    const maizvision::Dataset empty;
    const auto emptyPred = maizvision::predictBatchOpenMP(
        empty, classifier.centroids(), maizvision::kDefaultFeatureCount, maizvision::kNumClasses, 2);
    expect(emptyPred.empty(), "cero muestras");

    const auto repeated = maizvision::predictBatchOpenMP(
        split.test, classifier.centroids(), maizvision::kDefaultFeatureCount,
        maizvision::kNumClasses, 4);
    expect(repeated == sequential, "repetición determinista");

    bool threw = false;
    try {
        maizvision::predictBatchOpenMP(
            split.test, classifier.centroids(), maizvision::kDefaultFeatureCount,
            maizvision::kNumClasses, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "cero hilos rechazado");

    return finish("test_openmp_classifier");
}
