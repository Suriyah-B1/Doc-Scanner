#pragma once

#include "types.hpp"

#include <opencv2/core.hpp>
#include <vector>

namespace scanner {

/**
 * @brief Configuration for projective transformation and resampling.
 */
struct HomographyConfig {
    double minDeterminantAbs{1e-6};
    double collinearityAreaEpsilon{1e-2};
    int interpolationFlags{1};  // cv::INTER_LINEAR default; cv::INTER_CUBIC supported
};

/**
 * @brief Interface for planar homography estimation and image warping.
 */
class IHomographySolver {
public:
    virtual ~IHomographySolver() = default;

    [[nodiscard]] virtual cv::Mat solve(
        const std::vector<cv::Point2f>& corners,
        const cv::Size& destinationSize) const = 0;

    [[nodiscard]] virtual cv::Mat warp(
        const cv::Mat& image,
        const cv::Mat& H,
        const cv::Size& destinationSize) const = 0;
};

/**
 * @brief Solves planar 8-DOF projective homographies and rectifies document regions.
 *
 * Mathematical rationale:
 *   A flat document observed by a pinhole camera undergoes a 2D projective
 *   transformation (homography) H in P^2: s * [x', y', 1]^T = H * [x, y, 1]^T,
 *   where H is a 3x3 non-singular matrix defined up to scale (8 degrees of freedom).
 *   Each point correspondence yields 2 linear constraints via the Direct Linear
 *   Transform (DLT); 4 non-collinear corners provide 8 equations for a unique
 *   normalized solution (h_33 = 1).
 *   Inverse warping maps each destination pixel (x', y') back to (x, y) = H^{-1} p'
 *   with bilinear/bicubic interpolation to avoid holes and aliasing.
 */
class HomographySolver final : public IHomographySolver {
public:
    explicit HomographySolver(HomographyConfig config = {}, LoggerPtr logger = nullptr);

    [[nodiscard]] cv::Mat solve(
        const std::vector<cv::Point2f>& corners,
        const cv::Size& destinationSize) const override;

    [[nodiscard]] cv::Mat warp(
        const cv::Mat& image,
        const cv::Mat& H,
        const cv::Size& destinationSize) const override;

private:
    HomographyConfig config_;
    LoggerPtr logger_;
};

}  // namespace scanner
