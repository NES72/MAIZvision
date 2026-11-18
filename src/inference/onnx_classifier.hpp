#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "vision/image_preprocessor.hpp"

namespace maizvision {

struct Prediction {
    int classId = -1;
    std::string className;
    float confidence = 0.0F;
    std::vector<float> probabilities;
};

// Softmax generico para un vector de logits.
std::vector<float> softmax(const std::vector<float>& logits);

class OnnxClassifier {
public:
    // numClasses: numero de clases del modelo (5 para enfermedades, 2 para gate).
    // classNames: nombres de las clases en el mismo orden que la salida del modelo.
    OnnxClassifier(const std::string& modelPath, int threads, int numClasses,
                   const std::vector<std::string>& classNames);

    Prediction predict(const ImageTensor& tensor);

    int numClasses() const { return numClasses_; }

private:
    int numClasses_;
    std::vector<std::string> classNames_;
    Ort::Env env_;
    Ort::Session session_;
    std::string inputName_;
    std::string outputName_;
};

}  // namespace maizvision
