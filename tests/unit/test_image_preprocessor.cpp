#include <cmath>
#include <iostream>
#include <stdexcept>

#include <opencv2/core.hpp>

#include "vision/image_preprocessor.hpp"

namespace {

void expectNear(float actual, float expected, float tolerance, const char* label) {
    if (std::fabs(actual - expected) > tolerance) {
        throw std::runtime_error(std::string(label) + " incorrecto");
    }
}

void expectTrue(bool condition, const char* label) {
    if (!condition) {
        throw std::runtime_error(label);
    }
}

}

int main() {
    try {
        const maizvision::ImageSize landscape = maizvision::computeResizeSize(400, 200, 256);
        expectTrue(landscape.width == 512 && landscape.height == 256, "resize horizontal");

        const maizvision::ImageSize portrait = maizvision::computeResizeSize(200, 400, 256);
        expectTrue(portrait.width == 256 && portrait.height == 512, "resize vertical");

        const maizvision::ImageSize square = maizvision::computeResizeSize(224, 224, 256);
        expectTrue(square.width == 256 && square.height == 256, "resize cuadrado");

        cv::Mat rgb(2, 2, CV_8UC3);
        rgb.at<cv::Vec3b>(0, 0) = cv::Vec3b(255, 0, 0);
        rgb.at<cv::Vec3b>(0, 1) = cv::Vec3b(0, 255, 0);
        rgb.at<cv::Vec3b>(1, 0) = cv::Vec3b(0, 0, 255);
        rgb.at<cv::Vec3b>(1, 1) = cv::Vec3b(128, 64, 32);

        maizvision::PreprocessConfig config;
        config.resizeSize = 2;
        config.cropSize = 2;
        const maizvision::ImageTensor tensor = maizvision::preprocessRgb(rgb, config);

        expectTrue(tensor.channels == 3 && tensor.height == 2 && tensor.width == 2,
                   "forma del tensor");
        expectTrue(tensor.values.size() == 12, "tamano del tensor");
        expectNear(tensor.values[0], (1.0F - 0.485F) / 0.229F, 1.0e-5F, "rojo");
        expectNear(tensor.values[4], (0.0F - 0.456F) / 0.224F, 1.0e-5F, "verde");
        expectNear(tensor.values[8], (0.0F - 0.406F) / 0.225F, 1.0e-5F, "azul");

        std::cout << "test_image_preprocessor OK\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "test_image_preprocessor FAIL: " << error.what() << "\n";
        return 1;
    }
}
