#include "homography_solver.hpp"

#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace scanner {

namespace {

double triangleArea2(const cv::Point2f& a, const cv::Point2f& b, const cv::Point2f& c) {
    return std::abs(
        static_cast<double>(b.x - a.x) * (c.y - a.y) -
        static_cast<double>(b.y - a.y) * (c.x - a.x));
}

bool hasCollinearTriple(const std::vector<cv::Point2f>& pts, double areaEpsilon) {
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = i + 1; j < 4; ++j) {
            for (std::size_t k = j + 1; k < 4; ++k) {
                if (triangleArea2(pts[i], pts[j], pts[k]) <= areaEpsilon) {
                    return true;
                }
            }
        }
    }
    return false;
}

}  // namespace

HomographySolver::HomographySolver(HomographyConfig config, LoggerPtr logger)
    : config_(config), logger_(std::move(logger)) {}

cv::Mat HomographySolver::solve(
    const std::vector<cv::Point2f>& corners,
    const cv::Size& destinationSize) const {
    if (corners.size() != 4) {
        throw std::invalid_argument("HomographySolver::solve: expected exactly 4 source corners");
    }
    if (destinationSize.width <= 0 || destinationSize.height <= 0) {
        throw std::invalid_argument("HomographySolver::solve: destinationSize must be positive");
    }
    for (const auto& pt : corners) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) {
            throw std::invalid_argument("HomographySolver::solve: corner coordinates must be finite");
        }
    }
    if (hasCollinearTriple(corners, config_.collinearityAreaEpsilon)) {
        throw std::invalid_argument("HomographySolver::solve: source corners contain a collinear triple");
    }

    const float maxX = static_cast<float>(destinationSize.width - 1);
    const float maxY = static_cast<float>(destinationSize.height - 1);
    const std::vector<cv::Point2f> dstCorners = {
        {0.0F, 0.0F},
        {maxX, 0.0F},
        {maxX, maxY},
        {0.0F, maxY}};

    cv::Mat H = cv::getPerspectiveTransform(corners, dstCorners);
    if (H.empty() || H.rows != 3 || H.cols != 3) {
        throw std::runtime_error("HomographySolver::solve: failed to compute 3x3 homography matrix");
    }

    const double det = cv::determinant(H);
    if (!std::isfinite(det) || std::abs(det) < config_.minDeterminantAbs) {
        throw std::runtime_error(
            "HomographySolver::solve: computed homography is singular or degenerate");
    }

    // Verify matrix invertibility explicitly via SVD/LU inversion check
    cv::Mat Hinv;
    const double invertStatus = cv::invert(H, Hinv, cv::DECOMP_LU);
    if (invertStatus == 0.0 || Hinv.empty()) {
        throw std::runtime_error("HomographySolver::solve: homography matrix is non-invertible");
    }

    if (logger_) {
        logger_->debug(
            "HomographySolver solved 3x3 H (det={:.6e}, dst={}x{})",
            det,
            destinationSize.width,
            destinationSize.height);
    }

    return H;
}

cv::Mat HomographySolver::warp(
    const cv::Mat& image,
    const cv::Mat& H,
    const cv::Size& destinationSize) const {
    if (image.empty()) {
        throw std::invalid_argument("HomographySolver::warp: input image is empty");
    }
    if (H.empty() || H.rows != 3 || H.cols != 3) {
        throw std::invalid_argument("HomographySolver::warp: H must be a non-empty 3x3 matrix");
    }
    if (destinationSize.width <= 0 || destinationSize.height <= 0) {
        throw std::invalid_argument("HomographySolver::warp: destinationSize must be positive");
    }

    const double det = cv::determinant(H);
    if (!std::isfinite(det) || std::abs(det) < config_.minDeterminantAbs) {
        throw std::invalid_argument("HomographySolver::warp: singular homography rejected");
    }

    cv::Mat warped;
    cv::warpPerspective(
        image,
        warped,
        H,
        destinationSize,
        config_.interpolationFlags,
        cv::BORDER_REPLICATE);

    return warped;
}

}  // namespace scanner
