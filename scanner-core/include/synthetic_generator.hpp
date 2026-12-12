#pragma once

#include <cstdint>
#include <opencv2/core.hpp>
#include <vector>

namespace scanner {

/**
 * @brief Parameters controlling synthetic document capture synthesis.
 */
struct SyntheticOptions {
    cv::Size canvasSize{1280, 960};
    cv::Size documentBaseSize{620, 877};  // A4-proportioned canonical sheet
    double maxRotationDeg{22.0};
    double perspectiveJitterRatio{0.10};
    double gaussianBlurSigma{0.0};        // 0 = sharp
    bool addLightingGradient{true};
    bool addShadowMask{true};
    uint32_t seed{42U};
};

/**
 * @brief Ground-truth bundle returned by SyntheticGenerator::generate().
 */
struct SyntheticSample {
    cv::Mat capturedImage;
    cv::Mat cleanDocument;
    std::vector<cv::Point2f> groundTruthCorners;       // Ordered TL, TR, BR, BL in capturedImage
    std::vector<cv::Point2f> destinationCorners;       // Canonical corners in cleanDocument
    cv::Mat groundTruthHomography;                    // 3x3 CV_64F mapping captured -> clean
};

/**
 * @brief Generates realistic synthetic document scenes with exact geometric ground truth
 *        for Stage 1.9 automated regression verification.
 */
class SyntheticGenerator {
public:
    [[nodiscard]] SyntheticSample generate(const SyntheticOptions& options = {}) const;
};

}  // namespace scanner
