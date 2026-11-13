#include "vision/image_preprocessor.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace maizvision {

namespace {

struct AxisCoefficients {
    int start = 0;
    std::vector<float> weights;
};

std::vector<AxisCoefficients> buildResizeCoefficients(int inputSize, int outputSize) {
    const double scale = static_cast<double>(inputSize) / outputSize;
    const double filterScale = std::max(scale, 1.0);
    const double support = filterScale;
    const double sampleScale = 1.0 / filterScale;
    std::vector<AxisCoefficients> table;
    table.reserve(static_cast<std::size_t>(outputSize));

    for (int outputIndex = 0; outputIndex < outputSize; ++outputIndex) {
        const double center = (outputIndex + 0.5) * scale;
        int start = static_cast<int>(center - support + 0.5);
        if (start < 0) {
            start = 0;
        }
        int end = static_cast<int>(center + support + 0.5);
        if (end > inputSize) {
            end = inputSize;
        }

        std::vector<float> weights;
        weights.reserve(static_cast<std::size_t>(std::max(0, end - start)));
        float total = 0.0F;
        for (int inputIndex = start; inputIndex < end; ++inputIndex) {
            const double distance = (inputIndex - center + 0.5) * sampleScale;
            const float weight = static_cast<float>(std::max(0.0, 1.0 - std::abs(distance)));
            weights.push_back(weight);
            total += weight;
        }
        if (total != 0.0F) {
            for (float& weight : weights) {
                weight /= total;
            }
        }
        table.push_back({start, std::move(weights)});
    }
    return table;
}

unsigned char toByte(float value) {
    value = std::max(0.0F, std::min(255.0F, value));
    return static_cast<unsigned char>(std::floor(value + 0.5F));
}

cv::Mat resizePilBilinear(const cv::Mat& image, const ImageSize& targetSize) {
    const std::vector<AxisCoefficients> horizontal =
        buildResizeCoefficients(image.cols, targetSize.width);
    const std::vector<AxisCoefficients> vertical =
        buildResizeCoefficients(image.rows, targetSize.height);

    std::vector<float> intermediate(
        static_cast<std::size_t>(targetSize.width) * image.rows * 3, 0.0F);
    for (int row = 0; row < image.rows; ++row) {
        const cv::Vec3b* source = image.ptr<cv::Vec3b>(row);
        for (int column = 0; column < targetSize.width; ++column) {
            const AxisCoefficients& coefficients = horizontal[static_cast<std::size_t>(column)];
            float red = 0.0F;
            float green = 0.0F;
            float blue = 0.0F;
            for (std::size_t index = 0; index < coefficients.weights.size(); ++index) {
                const cv::Vec3b& pixel =
                    source[coefficients.start + static_cast<int>(index)];
                const float weight = coefficients.weights[index];
                red += static_cast<float>(pixel[0]) * weight;
                green += static_cast<float>(pixel[1]) * weight;
                blue += static_cast<float>(pixel[2]) * weight;
            }
            const std::size_t destination =
                (static_cast<std::size_t>(row) * targetSize.width + column) * 3;
            intermediate[destination] = red;
            intermediate[destination + 1] = green;
            intermediate[destination + 2] = blue;
        }
    }

    cv::Mat output(targetSize.height, targetSize.width, CV_8UC3);
    for (int row = 0; row < targetSize.height; ++row) {
        const AxisCoefficients& coefficients = vertical[static_cast<std::size_t>(row)];
        for (int column = 0; column < targetSize.width; ++column) {
            float red = 0.0F;
            float green = 0.0F;
            float blue = 0.0F;
            for (std::size_t index = 0; index < coefficients.weights.size(); ++index) {
                const std::size_t source =
                    ((static_cast<std::size_t>(coefficients.start) + index) *
                         targetSize.width +
                     column) *
                    3;
                const float weight = coefficients.weights[index];
                red += intermediate[source] * weight;
                green += intermediate[source + 1] * weight;
                blue += intermediate[source + 2] * weight;
            }
            cv::Vec3b& pixel = output.at<cv::Vec3b>(row, column);
            pixel[0] = toByte(red);
            pixel[1] = toByte(green);
            pixel[2] = toByte(blue);
        }
    }
    return output;
}

cv::Mat centerCrop(const cv::Mat& image, int cropSize) {
    const int cropWidth = std::min(cropSize, image.cols);
    const int cropHeight = std::min(cropSize, image.rows);
    const int left = static_cast<int>(std::nearbyint((image.cols - cropWidth) / 2.0));
    const int top = static_cast<int>(std::nearbyint((image.rows - cropHeight) / 2.0));

    if (cropWidth == cropSize && cropHeight == cropSize) {
        return image(cv::Rect(left, top, cropSize, cropSize)).clone();
    }

    cv::Mat canvas(cropSize, cropSize, image.type(), cv::Scalar::all(0));
    const int destinationLeft = (cropSize - cropWidth) / 2;
    const int destinationTop = (cropSize - cropHeight) / 2;
    image(cv::Rect(left, top, cropWidth, cropHeight))
        .copyTo(canvas(cv::Rect(destinationLeft, destinationTop, cropWidth, cropHeight)));
    return canvas;
}

void validateConfig(const PreprocessConfig& config) {
    if (config.resizeSize <= 0 || config.cropSize <= 0) {
        throw std::invalid_argument("resizeSize and cropSize must be positive");
    }
    for (int channel = 0; channel < 3; ++channel) {
        if (config.std[static_cast<std::size_t>(channel)] == 0.0F) {
            throw std::invalid_argument("normalization std must be non-zero");
        }
    }
}

}

ImageSize computeResizeSize(int width, int height, int shortSide) {
    if (width <= 0 || height <= 0 || shortSide <= 0) {
        throw std::invalid_argument("image dimensions and shortSide must be positive");
    }

    if (width <= height) {
        return {shortSide, std::max(1, static_cast<int>(std::floor(
                                      static_cast<double>(shortSide) * height / width)))};
    }

    return {std::max(1, static_cast<int>(std::floor(
                          static_cast<double>(shortSide) * width / height))),
            shortSide};
}

cv::Mat loadImageRgb(const std::string& path) {
    const cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    if (bgr.empty()) {
        throw std::runtime_error("No se pudo leer la imagen: " + path);
    }

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    return rgb;
}

ImageTensor preprocessRgb(const cv::Mat& rgb, const PreprocessConfig& config) {
    validateConfig(config);
    if (rgb.empty()) {
        throw std::invalid_argument("La imagen RGB esta vacia");
    }

    cv::Mat rgbImage;
    if (rgb.channels() == 1) {
        cv::cvtColor(rgb, rgbImage, cv::COLOR_GRAY2RGB);
    } else if (rgb.channels() == 3) {
        rgbImage = rgb;
    } else {
        throw std::invalid_argument("La imagen debe tener 1 o 3 canales");
    }

    const ImageSize resizedSize = computeResizeSize(rgbImage.cols, rgbImage.rows, config.resizeSize);
    cv::Mat resized;
    if (resizedSize.width == rgbImage.cols && resizedSize.height == rgbImage.rows) {
        resized = rgbImage;
    } else {
        resized = resizePilBilinear(rgbImage, resizedSize);
    }

    const cv::Mat cropped = centerCrop(resized, config.cropSize);

    ImageTensor tensor;
    tensor.channels = 3;
    tensor.height = config.cropSize;
    tensor.width = config.cropSize;
    tensor.values.resize(static_cast<std::size_t>(tensor.channels) * tensor.height * tensor.width);

    const std::size_t planeSize = static_cast<std::size_t>(tensor.height) * tensor.width;
    for (int row = 0; row < tensor.height; ++row) {
        const cv::Vec3b* source = cropped.ptr<cv::Vec3b>(row);
        for (int column = 0; column < tensor.width; ++column) {
            for (int channel = 0; channel < tensor.channels; ++channel) {
                const float value = static_cast<float>(source[column][channel]) / 255.0F;
                tensor.values[static_cast<std::size_t>(channel) * planeSize +
                              static_cast<std::size_t>(row) * tensor.width + column] =
                    (value - config.mean[static_cast<std::size_t>(channel)]) /
                    config.std[static_cast<std::size_t>(channel)];
            }
        }
    }

    return tensor;
}

ImageTensor preprocessImageBytes(const std::string& bytes, const PreprocessConfig& config) {
    std::vector<uchar> buffer(bytes.begin(), bytes.end());
    const cv::Mat bgr = cv::imdecode(buffer, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    if (bgr.empty()) {
        throw std::invalid_argument("No se pudo decodificar la imagen");
    }
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    return preprocessRgb(rgb, config);
}
ImageTensor preprocessImageFile(const std::string& path, const PreprocessConfig& config) {
    return preprocessRgb(loadImageRgb(path), config);
}

}
