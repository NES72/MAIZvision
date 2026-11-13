#pragma once

#include <array>
#include <string>

#include <onnxruntime_cxx_api.h>

#include "vision/image_preprocessor.hpp"

namespace maizvision {

struct Prediction {
    int classId = -1;
    std::string className;
    float confidence = 0.0F;
    std::array<float, 5> probabilities{};
};

std::array<float, 5> softmax(const std::array<float, 5>& logits);

class OnnxClassifier {
public:
    explicit OnnxClassifier(const std::string& modelPath, int threads = 4);

    Prediction predict(const ImageTensor& tensor);

private:
    Ort::Env env_;
    Ort::Session session_;
    std::string inputName_;
    std::string outputName_;
};

}  // namespace maizvision
