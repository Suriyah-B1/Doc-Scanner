#include "illumination_corrector.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

namespace scanner {

namespace {

int computeOddKernelSize(const cv::Size& size, const IlluminationConfig& cfg) {
    const int maxDim = std::max(size.width, size.height);
    int k = std::clamp(maxDim / std::max(1, cfg.morphKernelRatioDivisor), cfg.minKernelSize, cfg.maxKernelSize);
    if ((k % 2) == 0) {
        ++k;
    }
    return k;
}

cv::Mat correctSingleChannel(const cv::Mat& channel8u, int kernelSize, const IlluminationConfig& cfg) {
    cv::Mat floatInput;
    channel8u.convertTo(floatInput, CV_32F);

    // Estimate the smooth paper illumination field L_hat(x,y):
    // For dark ink on light paper, morphological closing (dilate then erode) erases
    // thin dark text strokes while preserving large cast shadows and light gradients.
    const cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE,
        cv::Size(kernelSize, kernelSize));
    cv::Mat background;
    cv::morphologyEx(floatInput, background, cv::MORPH_CLOSE, kernel);

    // Smooth residual morphological blockiness with a broad Gaussian filter
    cv::GaussianBlur(background, background, cv::Size(kernelSize, kernelSize), 0.0);

    // Clamp background denominator to avoid amplifying dark border noise
    cv::max(background, static_cast<float>(cfg.backgroundFloor), background);

    // Multiplicative reflectance recovery: Corrected = Input / Background
    cv::Mat corrected;
    cv::divide(floatInput, background, corrected, 255.0);

    // Normalize softly onto [0, 255] without hard-clipping dark ink strokes
    cv::Mat normalized;
    cv::normalize(corrected, normalized, 0.0, 255.0, cv::NORM_MINMAX, CV_8U);
    return normalized;
}

}  // namespace

IlluminationCorrector::IlluminationCorrector(IlluminationConfig config, LoggerPtr logger)
    : config_(config), logger_(std::move(logger)) {}

cv::Mat IlluminationCorrector::normalize(const cv::Mat& image) const {
    if (image.empty()) {
        throw std::invalid_argument("IlluminationCorrector::normalize: input image is empty");
    }

    const int kernelSize = computeOddKernelSize(image.size(), config_);

    if (image.channels() == 1) {
        return correctSingleChannel(image, kernelSize, config_);
    }

    // Preserve chromaticity by normalizing the Luminance (L*) channel in CIE Lab space,
    // preventing color shifts on highlighted receipts or colored paper stocks.
    if (image.channels() == 3 || image.channels() == 4) {
        cv::Mat bgr;
        if (image.channels() == 4) {
            cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
        } else {
            bgr = image;
        }

        cv::Mat lab;
        cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
        std::vector<cv::Mat> planes;
        cv::split(lab, planes);

        planes[0] = correctSingleChannel(planes[0], kernelSize, config_);

        cv::Mat mergedLab;
        cv::merge(planes, mergedLab);
        cv::Mat outputBgr;
        cv::cvtColor(mergedLab, outputBgr, cv::COLOR_Lab2BGR);

        if (logger_) {
            logger_->debug("IlluminationCorrector normalized Lab L-channel (kernel={}px)", kernelSize);
        }
        return outputBgr;
    }

    throw std::invalid_argument("IlluminationCorrector::normalize: unsupported channel count");
}

}  // namespace scanner
