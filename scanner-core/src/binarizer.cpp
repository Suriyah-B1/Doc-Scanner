#include "binarizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace scanner {

namespace {

cv::Mat ensureGray8U(const cv::Mat& image) {
    if (image.empty()) {
        throw std::invalid_argument("AdaptiveBinarizer: input image is empty");
    }
    cv::Mat gray;
    if (image.channels() == 1) {
        gray = image;
    } else if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
        throw std::invalid_argument("AdaptiveBinarizer: unsupported channel count");
    }

    if (gray.type() != CV_8UC1) {
        cv::Mat converted;
        gray.convertTo(converted, CV_8UC1);
        return converted;
    }
    return gray;
}

/**
 * @brief Computes exact per-pixel local mean m(x,y) and local standard deviation s(x,y)
 *        in O(W * H) time using integral images (summed-area tables) regardless of window size.
 */
void computeLocalMeanAndStdDev(
    const cv::Mat& gray8u,
    int windowSize,
    cv::Mat& localMean,
    cv::Mat& localStdDev) {
    const int radius = windowSize / 2;
    cv::Mat padded;
    cv::copyMakeBorder(gray8u, padded, radius, radius, radius, radius, cv::BORDER_REFLECT_101);

    cv::Mat integralSum;
    cv::Mat integralSqSum;
    cv::integral(padded, integralSum, integralSqSum, CV_64F, CV_64F);

    const int rows = gray8u.rows;
    const int cols = gray8u.cols;
    localMean.create(rows, cols, CV_64F);
    localStdDev.create(rows, cols, CV_64F);

    const double invArea = 1.0 / static_cast<double>(windowSize * windowSize);

    for (int r = 0; r < rows; ++r) {
        const int r0 = r;
        const int r1 = r + windowSize;
        const double* sumTop = integralSum.ptr<double>(r0);
        const double* sumBot = integralSum.ptr<double>(r1);
        const double* sqTop = integralSqSum.ptr<double>(r0);
        const double* sqBot = integralSqSum.ptr<double>(r1);

        double* meanRow = localMean.ptr<double>(r);
        double* stdRow = localStdDev.ptr<double>(r);

        for (int c = 0; c < cols; ++c) {
            const int c0 = c;
            const int c1 = c + windowSize;

            const double sum = sumBot[c1] - sumTop[c1] - sumBot[c0] + sumTop[c0];
            const double sqSum = sqBot[c1] - sqTop[c1] - sqBot[c0] + sqTop[c0];

            const double mean = sum * invArea;
            const double variance = std::max(0.0, (sqSum * invArea) - (mean * mean));

            meanRow[c] = mean;
            stdRow[c] = std::sqrt(variance);
        }
    }
}

}  // namespace

AdaptiveBinarizer::AdaptiveBinarizer(BinarizerConfig config, LoggerPtr logger)
    : config_(config), logger_(std::move(logger)) {
    if (config_.windowSize < 3 || (config_.windowSize % 2) == 0) {
        throw std::invalid_argument("AdaptiveBinarizer: windowSize must be an odd integer >= 3");
    }
    if (config_.dynamicRangeR <= 0.0) {
        throw std::invalid_argument("AdaptiveBinarizer: dynamicRangeR must be positive");
    }
}

cv::Mat AdaptiveBinarizer::sauvola(const cv::Mat& image) const {
    const cv::Mat gray = ensureGray8U(image);

    cv::Mat mean;
    cv::Mat stddev;
    computeLocalMeanAndStdDev(gray, config_.windowSize, mean, stddev);

    cv::Mat output(gray.size(), CV_8UC1);
    const double k = config_.sauvolaK;
    const double invR = 1.0 / config_.dynamicRangeR;

    for (int r = 0; r < gray.rows; ++r) {
        const uint8_t* src = gray.ptr<uint8_t>(r);
        const double* mPtr = mean.ptr<double>(r);
        const double* sPtr = stddev.ptr<double>(r);
        uint8_t* dst = output.ptr<uint8_t>(r);

        for (int c = 0; c < gray.cols; ++c) {
            // T_Sauvola(x,y) = m(x,y) * (1 + k * (s(x,y)/R - 1))
            const double threshold = mPtr[c] * (1.0 + k * (sPtr[c] * invR - 1.0));
            dst[c] = (static_cast<double>(src[c]) > threshold) ? 255U : 0U;
        }
    }

    if (logger_) {
        logger_->debug(
            "AdaptiveBinarizer::sauvola completed (window={}, k={:.3f}, R={:.1f})",
            config_.windowSize,
            k,
            config_.dynamicRangeR);
    }

    return output;
}

cv::Mat AdaptiveBinarizer::niblack(const cv::Mat& image) const {
    const cv::Mat gray = ensureGray8U(image);

    cv::Mat mean;
    cv::Mat stddev;
    computeLocalMeanAndStdDev(gray, config_.windowSize, mean, stddev);

    cv::Mat output(gray.size(), CV_8UC1);
    const double k = config_.niblackK;

    for (int r = 0; r < gray.rows; ++r) {
        const uint8_t* src = gray.ptr<uint8_t>(r);
        const double* mPtr = mean.ptr<double>(r);
        const double* sPtr = stddev.ptr<double>(r);
        uint8_t* dst = output.ptr<uint8_t>(r);

        for (int c = 0; c < gray.cols; ++c) {
            // T_Niblack(x,y) = m(x,y) + k * s(x,y)
            const double threshold = mPtr[c] + k * sPtr[c];
            dst[c] = (static_cast<double>(src[c]) > threshold) ? 255U : 0U;
        }
    }

    if (logger_) {
        logger_->debug(
            "AdaptiveBinarizer::niblack completed (window={}, k={:.3f})",
            config_.windowSize,
            k);
    }

    return output;
}

cv::Mat AdaptiveBinarizer::binarize(const cv::Mat& image, ThresholdMethod method) const {
    switch (method) {
        case ThresholdMethod::SAUVOLA:
            return sauvola(image);
        case ThresholdMethod::NIBLACK:
            return niblack(image);
        default:
            throw std::invalid_argument("AdaptiveBinarizer: unknown threshold method");
    }
}

}  // namespace scanner
