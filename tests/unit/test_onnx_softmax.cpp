#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "inference/onnx_classifier.hpp"

namespace {

void expectNear(float actual, float expected, float tolerance, const char* label) {
    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string(label) + " incorrecto");
    }
}

}

int main() {
    try {
        const std::array<float, 5> uniform = maizvision::softmax({0.0F, 0.0F, 0.0F, 0.0F, 0.0F});
        for (const float probability : uniform) {
            expectNear(probability, 0.2F, 1.0e-6F, "softmax uniforme");
        }

        const std::array<float, 5> dominant =
            maizvision::softmax({1000.0F, 0.0F, 0.0F, 0.0F, 0.0F});
        expectNear(dominant[0], 1.0F, 1.0e-6F, "softmax dominante");
        float sum = 0.0F;
        for (const float probability : dominant) {
            sum += probability;
        }
        expectNear(sum, 1.0F, 1.0e-6F, "suma softmax");

        std::cout << "test_onnx_softmax OK\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "test_onnx_softmax FAIL: " << error.what() << "\n";
        return 1;
    }
}
