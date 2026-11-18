#include "pipeline/quality_gate.hpp"

#include <chrono>

#include <opencv2/imgproc.hpp>

namespace maizvision {

QualityGateResult evaluateQuality(const cv::Mat& rgb, const QualityGateConfig& config) {
    const auto start = std::chrono::steady_clock::now();
    QualityGateResult result;

    if (rgb.empty() || rgb.channels() != 3) {
        result.reason = "invalid_image";
        const auto end = std::chrono::steady_clock::now();
        result.stageMs = std::chrono::duration<double, std::milli>(end - start).count();
        return result;
    }

    if (rgb.cols < config.minSidePixels || rgb.rows < config.minSidePixels) {
        result.reason = "too_small";
        const auto end = std::chrono::steady_clock::now();
        result.stageMs = std::chrono::duration<double, std::milli>(end - start).count();
        return result;
    }

    cv::Mat gray;
    cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);

    // Nitidez: varianza del Laplaciano.
    cv::Mat laplacian;
    cv::Laplacian(gray, laplacian, CV_64F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(laplacian, mean, stddev);
    result.sharpness = stddev[0] * stddev[0];

    // Iluminacion: media de luminancia.
    cv::Scalar meanGray = cv::mean(gray);
    result.brightness = meanGray[0];

    // Mascara verde en HSV.
    cv::Mat hsv;
    cv::cvtColor(rgb, hsv, cv::COLOR_RGB2HSV);
    cv::Mat greenMask;
    cv::inRange(hsv, cv::Scalar(25, 45, 40), cv::Scalar(95, 255, 255), greenMask);

    const double totalPixels = static_cast<double>(rgb.rows * rgb.cols);
    const double greenPixels = static_cast<double>(cv::countNonZero(greenMask));
    result.greenRatio = greenPixels / totalPixels;

    // Componente conexo mayor de la mascara verde.
    cv::Mat labels, stats, centroids;
    const int numLabels = cv::connectedComponentsWithStats(greenMask, labels, stats, centroids, 8, CV_32S);
    double largestArea = 0.0;
    double largestAspectRatio = 1.0;
    for (int i = 1; i < numLabels; ++i) {
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area > largestArea) {
            largestArea = area;
            const int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
            const int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
            largestAspectRatio = (h > 0) ? static_cast<double>(w) / h : 1.0;
        }
    }
    result.leafAreaRatio = largestArea / totalPixels;

    // Decision: requiere verde suficiente Y un componente grande con forma plausible.
    if (result.sharpness < config.sharpnessMin) {
        result.reason = "blur";
    } else if (result.brightness < config.brightnessMin) {
        result.reason = "low_light";
    } else if (result.brightness > config.brightnessMax) {
        result.reason = "overexposed";
    } else if (result.greenRatio < config.greenRatioMin) {
        result.reason = "no_leaf";
    } else if (result.leafAreaRatio < config.leafAreaMin) {
        result.reason = "too_small";
    } else if (largestAspectRatio < config.minAspectRatio ||
               largestAspectRatio > config.maxAspectRatio) {
        result.reason = "no_leaf";
    } else {
        result.valid = true;
        result.reason = "ok";
    }

    const auto end = std::chrono::steady_clock::now();
    result.stageMs = std::chrono::duration<double, std::milli>(end - start).count();
    return result;
}

}  // namespace maizvision