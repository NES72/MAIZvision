#pragma once

#include <array>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace maizvision {

struct ImageSize {
    int width = 0;
    int height = 0;
};

struct ImageTensor {
    std::vector<float> values;
    int channels = 0;
    int height = 0;
    int width = 0;
};

struct PreprocessConfig {
    int resizeSize = 256;
    int cropSize = 224;
    std::array<float, 3> mean{{0.485F, 0.456F, 0.406F}};
    std::array<float, 3> std{{0.229F, 0.224F, 0.225F}};
};

ImageSize computeResizeSize(int width, int height, int shortSide);

cv::Mat loadImageRgb(const std::string& path);

ImageTensor preprocessRgb(const cv::Mat& rgb, const PreprocessConfig& config = {});

ImageTensor preprocessImageFile(const std::string& path, const PreprocessConfig& config = {});

ImageTensor preprocessImageBytes(const std::string& bytes, const PreprocessConfig& config = {});

}  // namespace maizvision
