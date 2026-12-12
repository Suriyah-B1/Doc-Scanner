#pragma once

#include "types.hpp"

#include <opencv2/core.hpp>

namespace scanner {

/**
 * @brief Configuration parameters for Sauvola and Niblack local adaptive binarization.
 */
struct BinarizerConfig {
    int windowSize{25};          // Must be odd >= 3
    double sauvolaK{0.20};       // Typical range [0.15, 0.50]
    double niblackK{-0.20};      // Typical negative bias [-0.30, -0.10]
    double dynamicRangeR{128.0}; // Dynamic range of std deviation (128 for 8-bit)
    ThresholdMethod defaultMethod{ThresholdMethod::SAUVOLA};
};

/**
 * @brief Interface for adaptive document binarization.
 */
class IAdaptiveBinarizer {
public:
    virtual ~IAdaptiveBinarizer() = default;
    [[nodiscard]] virtual cv::Mat sauvola(const cv::Mat& image) const = 0;
    [[nodiscard]] virtual cv::Mat niblack(const cv::Mat& image) const = 0;
    [[nodiscard]] virtual cv::Mat binarize(
        const cv::Mat& image,
        ThresholdMethod method) const = 0;
};

/**
 * @brief Implements O(N) integral-image accelerated Sauvola and Niblack binarization.
 *
 * Mathematical rationale:
 *   1. Niblack (1986):
 *        T_N(x,y) = m(x,y) + k * s(x,y)
 *      where m(x,y) and s(x,y) are local mean and standard deviation over a w x w
 *      neighborhood, and k < 0 (e.g. -0.2). In uniform bright paper regions where
 *      s(x,y) -> 0, T_N approaches m(x,y), making Niblack sensitive to background noise.
 *
 *   2. Sauvola & Pietikainen (2000):
 *        T_S(x,y) = m(x,y) * [ 1 + k * ( (s(x,y) / R) - 1 ) ]
 *      where k > 0 (e.g. 0.2) and R = 128 for 8-bit images. When a region is uniform
 *      paper (s << R), the bracketed factor is (1 - k) < 1, lowering the threshold
 *      below m(x,y) and cleanly suppressing ghosting/paper-grain noise.
 */
class AdaptiveBinarizer final : public IAdaptiveBinarizer {
public:
    explicit AdaptiveBinarizer(BinarizerConfig config = {}, LoggerPtr logger = nullptr);

    [[nodiscard]] cv::Mat sauvola(const cv::Mat& image) const override;
    [[nodiscard]] cv::Mat niblack(const cv::Mat& image) const override;
    [[nodiscard]] cv::Mat binarize(
        const cv::Mat& image,
        ThresholdMethod method) const override;

    [[nodiscard]] const BinarizerConfig& config() const noexcept { return config_; }

private:
    BinarizerConfig config_;
    LoggerPtr logger_;
};

}  // namespace scanner
