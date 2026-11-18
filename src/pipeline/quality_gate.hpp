#pragma once

#include <string>

#include <opencv2/core.hpp>

namespace maizvision {

struct QualityGateConfig {
    double sharpnessMin = 50.0;
    double brightnessMin = 30.0;
    double brightnessMax = 240.0;
    double leafAreaMin = 0.10;
    double greenRatioMin = 0.05;
    double minAspectRatio = 0.25;
    double maxAspectRatio = 4.0;
    int minSidePixels = 200;
};

struct QualityGateResult {
    bool valid = false;
    std::string reason = "no_leaf";
    double sharpness = 0.0;
    double brightness = 0.0;
    double leafAreaRatio = 0.0;
    double greenRatio = 0.0;
    double stageMs = 0.0;
};

// Evalua la calidad de un fotograma RGB. No modifica la entrada.
QualityGateResult evaluateQuality(const cv::Mat& rgb, const QualityGateConfig& config = {});

}  // namespace maizvision