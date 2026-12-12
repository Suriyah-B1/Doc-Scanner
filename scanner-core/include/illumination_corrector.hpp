#pragma once

#include "types.hpp"

#include <opencv2/core.hpp>

namespace scanner {

/**
 * @brief Configuration for background shading estimation and division normalization.
 */
struct IlluminationConfig {
    int morphKernelRatioDivisor{20};  // Kernel size ~ max(dim) / divisor (odd >= 15)
    int minKernelSize{21};
    int maxKernelSize{101};
    double backgroundFloor{16.0};     // Prevents division-by-zero / noise blow-up
    double outputLowPercentile{1.0};  // Soft contrast stretch without clipping ink
    double outputHighPercentile{99.5};
};

/**
 * @brief Interface for illumination & shadow normalization.
 */
class IIlluminationCorrector {
public:
    virtual ~IIlluminationCorrector() = default;
    [[nodiscard]] virtual cv::Mat normalize(const cv::Mat& image) const = 0;
};

/**
 * @brief Removes uneven illumination, cast shadows, and specular hotspots.
 *
 * Mathematical rationale:
 *   Under a Lambertian reflectance model, an observed pixel intensity is
 *   I(x,y) = R(x,y) * L(x,y), where R(x,y) is intrinsic paper/ink reflectance
 *   and L(x,y) is the slowly varying illumination field.
 *   Because ink strokes are thin dark structures relative to page dimensions,
 *   grayscale morphological opening (or closing on dark-on-light pages: erosion
 *   followed by dilation on inverted, or direct dilation on light paper) suppresses
 *   narrow dark strokes while preserving the smooth paper illumination surface L_hat.
 *   Specifically, grayscale closing (dilate then erode) on bright paper with dark text
 *   estimates the local paper envelope L_hat(x,y). Dividing I / L_hat cancels
 *   multiplicative shading gradients and normalizes paper background to unity.
 */
class IlluminationCorrector final : public IIlluminationCorrector {
public:
    explicit IlluminationCorrector(
        IlluminationConfig config = {},
        LoggerPtr logger = nullptr);

    [[nodiscard]] cv::Mat normalize(const cv::Mat& image) const override;

private:
    IlluminationConfig config_;
    LoggerPtr logger_;
};

}  // namespace scanner
