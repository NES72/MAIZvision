#include "inference/onnx_classifier.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "inference/model_metadata.hpp"

namespace maizvision {

namespace {

Ort::SessionOptions makeSessionOptions(int threads) {
    if (threads <= 0) {
        throw std::invalid_argument("threads must be positive");
    }

    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return options;
}

}

std::vector<float> softmax(const std::vector<float>& logits) {
    if (logits.empty()) return {};
    const float maximum = *std::max_element(logits.begin(), logits.end());
    std::vector<double> exponentials(logits.size(), 0.0);
    double sum = 0.0;
    for (std::size_t index = 0; index < logits.size(); ++index) {
        exponentials[index] = std::exp(static_cast<double>(logits[index] - maximum));
        sum += exponentials[index];
    }

    std::vector<float> probabilities(logits.size(), 0.0F);
    for (std::size_t index = 0; index < probabilities.size(); ++index) {
        probabilities[index] = static_cast<float>(exponentials[index] / sum);
    }
    return probabilities;
}

OnnxClassifier::OnnxClassifier(const std::string& modelPath, int threads, int numClasses,
                               const std::vector<std::string>& classNames)
    : numClasses_(numClasses),
      classNames_(classNames),
      env_(ORT_LOGGING_LEVEL_WARNING, "maizvision"),
      session_(env_, modelPath.c_str(), makeSessionOptions(threads)) {
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1) {
        throw std::runtime_error("El modelo debe tener una entrada y una salida");
    }

    const auto inputShape = session_.GetInputTypeInfo(0)
                                .GetTensorTypeAndShapeInfo()
                                .GetShape();
    if (inputShape.size() != 4 || inputShape[1] != 3 || inputShape[2] != kModelInputSize ||
        inputShape[3] != kModelInputSize) {
        throw std::runtime_error("Forma de entrada ONNX incompatible");
    }

    const auto outputShape = session_.GetOutputTypeInfo(0)
                                 .GetTensorTypeAndShapeInfo()
                                 .GetShape();
    if (outputShape.size() != 2 || (outputShape[1] > 0 && outputShape[1] != numClasses_)) {
        throw std::runtime_error("Forma de salida ONNX incompatible");
    }

    Ort::AllocatorWithDefaultOptions allocator;
    const auto inputName = session_.GetInputNameAllocated(0, allocator);
    const auto outputName = session_.GetOutputNameAllocated(0, allocator);
    if (!inputName || !outputName) {
        throw std::runtime_error("No se pudieron obtener los nombres de entrada/salida ONNX");
    }
    inputName_ = inputName.get();
    outputName_ = outputName.get();
}

Prediction OnnxClassifier::predict(const ImageTensor& tensor) {
    const std::size_t expectedValues =
        static_cast<std::size_t>(tensor.channels) * tensor.height * tensor.width;
    if (tensor.channels != 3 || tensor.height != kModelInputSize ||
        tensor.width != kModelInputSize || tensor.values.size() != expectedValues) {
        throw std::invalid_argument("Tensor de entrada incompatible con el modelo");
    }

    const std::array<std::int64_t, 4> inputShape{
        1, tensor.channels, tensor.height, tensor.width};
    Ort::MemoryInfo memoryInfo =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memoryInfo, const_cast<float*>(tensor.values.data()), tensor.values.size(),
        inputShape.data(), inputShape.size());

    const char* inputNames[] = {inputName_.c_str()};
    const char* outputNames[] = {outputName_.c_str()};
    Ort::RunOptions runOptions{nullptr};
    std::vector<Ort::Value> outputs = session_.Run(
        runOptions, inputNames, &inputTensor, 1, outputNames, 1);

    if (outputs.size() != 1) {
        throw std::runtime_error("ONNX Runtime devolvio un numero inesperado de salidas");
    }

    const auto outputInfo = outputs[0].GetTensorTypeAndShapeInfo();
    if (outputInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("La salida ONNX no es float32");
    }
    if (outputInfo.GetElementCount() != static_cast<std::size_t>(numClasses_)) {
        throw std::runtime_error("La salida ONNX no contiene el numero esperado de logits");
    }

    const float* logits = outputs[0].GetTensorData<float>();
    std::vector<float> logitVec(logits, logits + numClasses_);

    Prediction prediction;
    prediction.probabilities = softmax(logitVec);
    prediction.classId = static_cast<int>(
        std::distance(prediction.probabilities.begin(),
                      std::max_element(prediction.probabilities.begin(),
                                       prediction.probabilities.end())));
    if (prediction.classId < 0 || prediction.classId >= numClasses_) {
        throw std::runtime_error("Indice de clase fuera de rango");
    }
    if (static_cast<std::size_t>(prediction.classId) < classNames_.size()) {
        prediction.className = classNames_[static_cast<std::size_t>(prediction.classId)];
    } else {
        prediction.className = "class_" + std::to_string(prediction.classId);
    }
    prediction.confidence = prediction.probabilities[static_cast<std::size_t>(prediction.classId)];
    return prediction;
}

}  // namespace maizvision