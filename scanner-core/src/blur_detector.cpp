#include "blur_detector.hpp"

#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace scanner {

namespace {

cv::Mat toGrayscale(const cv::Mat& image) {
    if (image.empty()) {
        throw std::invalid_argument("BlurDetector: input image is empty");
    }
    if (image.channels() == 1) {
        return image;
    }
    cv::Mat gray;
    if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
        throw std::invalid_argument("BlurDetector: unsupported channel count");
    }
    return gray;
}

}  // namespace

BlurDetector::BlurDetector(BlurDetectorConfig config, LoggerPtr logger)
    : config_(config), logger_(std::move(logger)) {
    if (config_.minVarianceThreshold < 0.0) {
        throw std::invalid_argument("BlurDetector: minVarianceThreshold must be non-negative");
    }
    if (config_.laplacianKernelSize <= 0 || (config_.laplacianKernelSize % 2) == 0) {
        throw std::invalid_argument("BlurDetector: laplacianKernelSize must be a positive odd integer");
    }
}

double BlurDetector::computeSharpness(const cv::Mat& image) const {
    const cv::Mat gray = toGrayscale(image);

    // Convolve with the discrete 2D Laplacian operator in 64-bit floating point
    // to prevent integer overflow/clipping on steep step edges.
    cv::Mat laplacian;
    cv::Laplacian(gray, laplacian, CV_64F, config_.laplacianKernelSize);

    cv::Scalar mean;
    cv::Scalar stddev;
    cv::meanStdDev(laplacian, mean, stddev);

    // Variance = (standard deviation)^2 = E[(L - mu)^2]
    const double variance = stddev[0] * stddev[0];

    if (logger_) {
        logger_->info(
            "BlurDetector sharpness={:.2f} (threshold={:.2f})",
            variance,
            config_.minVarianceThreshold);
    }
    return variance;
}

bool BlurDetector::isSharpEnough(const cv::Mat& image) const {
    return assessQuality(image) == FrameQuality::ACCEPTED;
}

FrameQuality BlurDetector::assessQuality(const cv::Mat& image) const {
    const double sharpness = computeSharpness(image);
    const FrameQuality quality =
        (sharpness >= config_.minVarianceThreshold)
            ? FrameQuality::ACCEPTED
            : FrameQuality::TOO_BLURRY;

    if (logger_) {
        logger_->debug(
            "BlurDetector decision={} score={:.2f} threshold={:.2f}",
            quality == FrameQuality::ACCEPTED ? "ACCEPTED" : "TOO_BLURRY",
            sharpness,
            config_.minVarianceThreshold);
    }
    return quality;
}

}  // namespace scanner
