#pragma once

#include "types.hpp"

#include <opencv2/core.hpp>

namespace scanner {

/**
 * @brief Configuration for Laplacian-variance focus assessment.
 */
struct BlurDetectorConfig {
    double minVarianceThreshold{100.0};
    int laplacianKernelSize{3};
};

/**
 * @brief Interface for frame sharpness evaluation to support dependency injection.
 */
class IBlurDetector {
public:
    virtual ~IBlurDetector() = default;
    [[nodiscard]] virtual double computeSharpness(const cv::Mat& image) const = 0;
    [[nodiscard]] virtual bool isSharpEnough(const cv::Mat& image) const = 0;
    [[nodiscard]] virtual FrameQuality assessQuality(const cv::Mat& image) const = 0;
};

/**
 * @brief Measures high-frequency edge energy via variance of the discrete Laplacian.
 *
 * Mathematical rationale:
 *   The 2D Laplacian operator nabla^2 I(x,y) = d^2 I / dx^2 + d^2 I / dy^2
 *   approximates second-order spatial derivatives. Sharp edges produce large
 *   positive and negative impulse responses, yielding a wide distribution of
 *   Laplacian magnitudes. Optical or motion blur acts as a low-pass filter,
 *   attenuating high spatial frequencies and collapsing the response toward zero.
 *   Therefore, Var(nabla^2 I) = E[(L - mu_L)^2] serves as a fast, monotonic,
 *   orientation-invariant sharpness metric.
 */
class BlurDetector final : public IBlurDetector {
public:
    explicit BlurDetector(BlurDetectorConfig config = {}, LoggerPtr logger = nullptr);

    [[nodiscard]] double computeSharpness(const cv::Mat& image) const override;
    [[nodiscard]] bool isSharpEnough(const cv::Mat& image) const override;
    [[nodiscard]] FrameQuality assessQuality(const cv::Mat& image) const override;

    [[nodiscard]] const BlurDetectorConfig& config() const noexcept { return config_; }

private:
    BlurDetectorConfig config_;
    LoggerPtr logger_;
};

}  // namespace scanner
