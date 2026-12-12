#pragma once

#include "types.hpp"

#include <opencv2/core.hpp>
#include <optional>
#include <vector>

namespace scanner {

/**
 * @brief Configuration parameters for page contour detection and selection.
 */
struct PageDetectorConfig {
    int gaussianKernelSize{5};
    double gaussianSigma{1.4};
    double cannyLowThreshold{50.0};
    double cannyHighThreshold{150.0};
    int morphCloseKernelSize{5};
    int morphCloseIterations{2};
    double approxEpsilonFactor{0.02};
    double minAreaRatio{0.10};
    double minAspectRatio{0.40};
    double maxAspectRatio{2.50};
};

/**
 * @brief Interface for document boundary extraction.
 */
class IPageDetector {
public:
    virtual ~IPageDetector() = default;
    [[nodiscard]] virtual std::optional<std::vector<cv::Point2f>> detectPage(
        const cv::Mat& image) const = 0;
};

/**
 * @brief Orders 4 quadrilateral vertices strictly clockwise starting from top-left:
 *        [top-left, top-right, bottom-right, bottom-left].
 *
 * Validation enforced:
 *   - Exactly 4 finite points
 *   - No duplicate / collapsed vertices
 *   - Strictly positive signed shoelace area (after clockwise ordering in image coords)
 *   - Convex quadrilateral
 *
 * @throws std::invalid_argument if validation fails.
 */
[[nodiscard]] std::vector<cv::Point2f> orderCornersClockwise(
    const std::vector<cv::Point2f>& pts);

/**
 * @brief Estimates canonical physical document format and @300 DPI pixel dimensions.
 */
class PageSizeEstimator {
public:
    struct Estimate {
        PageFormat format{PageFormat::UNKNOWN};
        cv::Size size{};
        double estimatedAspectRatio{1.0};
    };

    explicit PageSizeEstimator(int targetDpi = 300, double formatTolerance = 0.12);

    [[nodiscard]] Estimate estimate(const std::vector<cv::Point2f>& orderedCorners) const;
    [[nodiscard]] cv::Size standardSizeFor(PageFormat format) const;

private:
    int targetDpi_;
    double formatTolerance_;
};

/**
 * @brief Extracts the largest valid convex quadrilateral page boundary from a scene.
 *
 * Mathematical rationale for contour approximation:
 *   Ramer-Douglas-Peucker (cv::approxPolyDP) recursively simplifies a closed contour
 *   curve by discarding vertices whose perpendicular distance to the line segment
 *   connecting endpoints is below epsilon = alpha * Perimeter. Choosing epsilon
 *   proportional to perimeter achieves scale-invariant polygonal simplification,
 *   reducing noisy pixel staircases along paper edges down to 4 dominant corners.
 */
class PageDetector final : public IPageDetector {
public:
    explicit PageDetector(PageDetectorConfig config = {}, LoggerPtr logger = nullptr);

    [[nodiscard]] std::optional<std::vector<cv::Point2f>> detectPage(
        const cv::Mat& image) const override;

    [[nodiscard]] const PageDetectorConfig& config() const noexcept { return config_; }

private:
    PageDetectorConfig config_;
    LoggerPtr logger_;
};

}  // namespace scanner
