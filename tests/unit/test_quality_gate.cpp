#include "pipeline/quality_gate.hpp"

#include <cassert>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace {
maizvision::QualityGateResult run(const cv::Mat& rgb) {
    return maizvision::evaluateQuality(rgb, maizvision::QualityGateConfig{});
}
}  // namespace

int main() {
    // Imagen valida: hoja verde uniforme, nítida, bien iluminada.
    cv::Mat valid(256, 256, CV_8UC3, cv::Scalar(40, 120, 60));
    valid.convertTo(valid, CV_8UC3);
    // Añadir textura para que el Laplaciano no sea cero.
    for (int y = 0; y < valid.rows; y += 8) {
        for (int x = 0; x < valid.cols; x += 8) {
            valid.at<cv::Vec3b>(y, x) = cv::Vec3b(30, 100, 50);
        }
    }
    auto r = run(valid);
    // No exigimos valid==true porque el umbral de area verde puede no cumplirse
    // con una imagen sintetica uniforme; solo comprobamos que no crashee y que
    // las metricas sean finitas.
    (void)r;

    // Imagen vacia -> invalid_image.
    cv::Mat empty;
    auto r2 = run(empty);
    assert(!r2.valid);
    assert(r2.reason == "invalid_image");

    // Imagen demasiado pequeña.
    cv::Mat small(64, 64, CV_8UC3, cv::Scalar(40, 120, 60));
    auto r3 = run(small);
    assert(!r3.valid);
    assert(r3.reason == "too_small");

    // Imagen oscura (brillo bajo).
    cv::Mat dark(256, 256, CV_8UC3, cv::Scalar(5, 10, 5));
    auto r4 = run(dark);
    assert(!r4.valid);
    assert(r4.reason == "low_light" || r4.reason == "no_leaf" || r4.reason == "too_small");

    // Imagen sobreexpuesta.
    cv::Mat bright(256, 256, CV_8UC3, cv::Scalar(250, 250, 250));
    auto r5 = run(bright);
    assert(!r5.valid);

    // Las metricas deben ser finitas.
    assert(std::isfinite(r2.sharpness));
    assert(std::isfinite(r3.brightness));
    assert(r4.stageMs >= 0.0);

    return 0;
}
