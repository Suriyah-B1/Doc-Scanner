#include "page_detector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace scanner {

namespace {

constexpr double kDuplicateEpsilonSq = 1e-2;

double signedPolygonArea(const std::vector<cv::Point2f>& poly) {
    double area = 0.0;
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const cv::Point2f& p1 = poly[i];
        const cv::Point2f& p2 = poly[(i + 1) % n];
        area += static_cast<double>(p1.x) * p2.y - static_cast<double>(p2.x) * p1.y;
    }
    return 0.5 * area;
}

double cross2D(const cv::Point2f& a, const cv::Point2f& b, const cv::Point2f& c) {
    const double abx = static_cast<double>(b.x - a.x);
    const double aby = static_cast<double>(b.y - a.y);
    const double bcx = static_cast<double>(c.x - b.x);
    const double bcy = static_cast<double>(c.y - b.y);
    return abx * bcy - aby * bcx;
}

bool isConvexQuad(const std::vector<cv::Point2f>& quad) {
    if (quad.size() != 4) {
        return false;
    }
    int positive = 0;
    int negative = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const double z = cross2D(quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]);
        if (std::abs(z) <= 1e-4) {
            return false;  // Degenerate / collinear consecutive edges
        }
        if (z > 0.0) {
            ++positive;
        } else {
            ++negative;
        }
    }
    return (positive == 4) || (negative == 4);
}

double euclideanDistance(const cv::Point2f& a, const cv::Point2f& b) {
    const double dx = static_cast<double>(b.x - a.x);
    const double dy = static_cast<double>(b.y - a.y);
    return std::hypot(dx, dy);
}

}  // namespace

std::vector<cv::Point2f> orderCornersClockwise(const std::vector<cv::Point2f>& pts) {
    if (pts.size() != 4) {
        throw std::invalid_argument("orderCornersClockwise: expected exactly 4 points");
    }

    for (std::size_t i = 0; i < 4; ++i) {
        if (!std::isfinite(pts[i].x) || !std::isfinite(pts[i].y)) {
            throw std::invalid_argument("orderCornersClockwise: point contains non-finite coordinates");
        }
        for (std::size_t j = i + 1; j < 4; ++j) {
            const double dx = static_cast<double>(pts[i].x - pts[j].x);
            const double dy = static_cast<double>(pts[i].y - pts[j].y);
            if ((dx * dx + dy * dy) < kDuplicateEpsilonSq) {
                throw std::invalid_argument("orderCornersClockwise: duplicate corners detected");
            }
        }
    }

    // Sort angularly around the centroid in image coordinates (+x right, +y down).
    // Increasing atan2(dy, dx) corresponds to clockwise visual ordering in image space!
    cv::Point2f centroid(0.0F, 0.0F);
    for (const auto& p : pts) {
        centroid += p;
    }
    centroid *= 0.25F;

    std::vector<cv::Point2f> cyclic = pts;
    std::sort(
        cyclic.begin(),
        cyclic.end(),
        [&centroid](const cv::Point2f& a, const cv::Point2f& b) {
            const double angA = std::atan2(a.y - centroid.y, a.x - centroid.x);
            const double angB = std::atan2(b.y - centroid.y, b.x - centroid.x);
            return angA < angB;
        });

    if (!isConvexQuad(cyclic)) {
        throw std::invalid_argument("orderCornersClockwise: corners do not form a convex quadrilateral");
    }

    const double area = signedPolygonArea(cyclic);
    if (area <= 0.0) {
        // Ensure strictly positive signed area in screen coordinates (clockwise visual traversal)
        std::reverse(cyclic.begin(), cyclic.end());
    }

    // Rotate cyclic array so that Top-Left (minimum x + y sum, tie-break by y) is index 0.
    // Because cyclic is ordered clockwise in screen space:
    // index 0 = TL, index 1 = TR, index 2 = BR, index 3 = BL.
    auto tlIt = std::min_element(
        cyclic.begin(),
        cyclic.end(),
        [](const cv::Point2f& a, const cv::Point2f& b) {
            const float sumA = a.x + a.y;
            const float sumB = b.x + b.y;
            if (std::abs(sumA - sumB) > 1e-3F) {
                return sumA < sumB;
            }
            return a.y < b.y;
        });

    std::rotate(cyclic.begin(), tlIt, cyclic.end());

    // Final invariant verification
    if (signedPolygonArea(cyclic) <= 0.0 || !isConvexQuad(cyclic)) {
        throw std::invalid_argument("orderCornersClockwise: failed clockwise convexity invariant");
    }

    return cyclic;
}

PageSizeEstimator::PageSizeEstimator(int targetDpi, double formatTolerance)
    : targetDpi_(targetDpi), formatTolerance_(formatTolerance) {
    if (targetDpi_ <= 0) {
        throw std::invalid_argument("PageSizeEstimator: targetDpi must be positive");
    }
}

cv::Size PageSizeEstimator::standardSizeFor(PageFormat format) const {
    const double scale = static_cast<double>(targetDpi_) / 300.0;
    switch (format) {
        case PageFormat::A4_PORTRAIT:
            return {
                static_cast<int>(std::lround(2480.0 * scale)),
                static_cast<int>(std::lround(3508.0 * scale))};
        case PageFormat::A4_LANDSCAPE:
            return {
                static_cast<int>(std::lround(3508.0 * scale)),
                static_cast<int>(std::lround(2480.0 * scale))};
        case PageFormat::LETTER_PORTRAIT:
            return {
                static_cast<int>(std::lround(2550.0 * scale)),
                static_cast<int>(std::lround(3300.0 * scale))};
        case PageFormat::LETTER_LANDSCAPE:
            return {
                static_cast<int>(std::lround(3300.0 * scale)),
                static_cast<int>(std::lround(2550.0 * scale))};
        case PageFormat::UNKNOWN:
        default:
            return {0, 0};
    }
}

PageSizeEstimator::Estimate PageSizeEstimator::estimate(
    const std::vector<cv::Point2f>& orderedCorners) const {
    if (orderedCorners.size() != 4) {
        throw std::invalid_argument("PageSizeEstimator: expected 4 ordered corners");
    }

    const double topWidth = euclideanDistance(orderedCorners[0], orderedCorners[1]);
    const double bottomWidth = euclideanDistance(orderedCorners[3], orderedCorners[2]);
    const double rightHeight = euclideanDistance(orderedCorners[1], orderedCorners[2]);
    const double leftHeight = euclideanDistance(orderedCorners[0], orderedCorners[3]);

    const double avgWidth = std::max(1.0, 0.5 * (topWidth + bottomWidth));
    const double avgHeight = std::max(1.0, 0.5 * (leftHeight + rightHeight));
    const double aspect = avgWidth / avgHeight;

    struct Candidate {
        PageFormat format;
        double targetAspect;
    };

    const std::vector<Candidate> candidates = {
        {PageFormat::A4_PORTRAIT, 2480.0 / 3508.0},      // ~0.7070
        {PageFormat::A4_LANDSCAPE, 3508.0 / 2480.0},     // ~1.4145
        {PageFormat::LETTER_PORTRAIT, 2550.0 / 3300.0},  // ~0.7727
        {PageFormat::LETTER_LANDSCAPE, 3300.0 / 2550.0}  // ~1.2941
    };

    PageFormat bestFormat = PageFormat::UNKNOWN;
    double bestError = std::numeric_limits<double>::infinity();

    for (const auto& candidate : candidates) {
        const double relError = std::abs(aspect - candidate.targetAspect) / candidate.targetAspect;
        if (relError < bestError) {
            bestError = relError;
            bestFormat = candidate.format;
        }
    }

    if (bestError <= formatTolerance_) {
        return Estimate{bestFormat, standardSizeFor(bestFormat), aspect};
    }

    // Fallback for receipts, square cards, or non-standard slips:
    // Normalize the shorter side to 1600px at 300 DPI equivalent while preserving aspect ratio.
    const double baseShortEdge = 1600.0 * (static_cast<double>(targetDpi_) / 300.0);
    int outW = 0;
    int outH = 0;
    if (aspect <= 1.0) {
        outW = std::max(64, static_cast<int>(std::lround(baseShortEdge)));
        outH = std::max(64, static_cast<int>(std::lround(baseShortEdge / aspect)));
    } else {
        outH = std::max(64, static_cast<int>(std::lround(baseShortEdge)));
        outW = std::max(64, static_cast<int>(std::lround(baseShortEdge * aspect)));
    }

    return Estimate{PageFormat::UNKNOWN, cv::Size(outW, outH), aspect};
}

PageDetector::PageDetector(PageDetectorConfig config, LoggerPtr logger)
    : config_(config), logger_(std::move(logger)) {}

std::optional<std::vector<cv::Point2f>> PageDetector::detectPage(const cv::Mat& image) const {
    if (image.empty()) {
        throw std::invalid_argument("PageDetector: input image is empty");
    }

    cv::Mat gray;
    if (image.channels() == 1) {
        gray = image;
    } else if (image.channels() == 3) {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    } else if (image.channels() == 4) {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
        throw std::invalid_argument("PageDetector: unsupported channel count");
    }

    // Suppress paper texture and sensor grain prior to gradient edge extraction.
    cv::Mat blurred;
    const int gk = (config_.gaussianKernelSize % 2 == 0)
                       ? config_.gaussianKernelSize + 1
                       : config_.gaussianKernelSize;
    cv::GaussianBlur(gray, blurred, cv::Size(gk, gk), config_.gaussianSigma);

    cv::Mat edges;
    cv::Canny(blurred, edges, config_.cannyLowThreshold, config_.cannyHighThreshold);

    // Bridge small gaps along shadowed or low-contrast document borders.
    const cv::Mat morphKernel = cv::getStructuringElement(
        cv::MORPH_RECT,
        cv::Size(config_.morphCloseKernelSize, config_.morphCloseKernelSize));
    cv::Mat closedEdges;
    cv::morphologyEx(
        edges,
        closedEdges,
        cv::MORPH_CLOSE,
        morphKernel,
        cv::Point(-1, -1),
        config_.morphCloseIterations);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(closedEdges, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    const double imageArea = static_cast<double>(image.rows) * static_cast<double>(image.cols);
    const double minValidArea = imageArea * config_.minAreaRatio;

    double bestArea = 0.0;
    std::optional<std::vector<cv::Point2f>> bestQuad;

    for (const auto& contour : contours) {
        const double rawArea = std::abs(cv::contourArea(contour));
        if (rawArea < minValidArea) {
            continue;
        }

        const double perimeter = cv::arcLength(contour, true);
        if (perimeter <= 0.0) {
            continue;
        }

        std::vector<cv::Point> approx;
        cv::approxPolyDP(contour, approx, config_.approxEpsilonFactor * perimeter, true);

        if (approx.size() != 4 || !cv::isContourConvex(approx)) {
            continue;
        }

        std::vector<cv::Point2f> candidateFloat;
        candidateFloat.reserve(4);
        for (const auto& pt : approx) {
            candidateFloat.emplace_back(static_cast<float>(pt.x), static_cast<float>(pt.y));
        }

        std::vector<cv::Point2f> ordered;
        try {
            ordered = orderCornersClockwise(candidateFloat);
        } catch (const std::invalid_argument&) {
            continue;
        }

        const double topW = euclideanDistance(ordered[0], ordered[1]);
        const double botW = euclideanDistance(ordered[3], ordered[2]);
        const double leftH = euclideanDistance(ordered[0], ordered[3]);
        const double rightH = euclideanDistance(ordered[1], ordered[2]);

        const double avgW = 0.5 * (topW + botW);
        const double avgH = 0.5 * (leftH + rightH);
        if (avgH <= 1.0 || avgW <= 1.0) {
            continue;
        }

        const double aspectRatio = avgW / avgH;
        if (aspectRatio < config_.minAspectRatio || aspectRatio > config_.maxAspectRatio) {
            continue;
        }

        if (rawArea > bestArea) {
            bestArea = rawArea;
            bestQuad = std::move(ordered);
        }
    }

    if (logger_) {
        if (bestQuad.has_value()) {
            logger_->info(
                "PageDetector located quadrilateral area={:.0f}px^2 ({:.1f}% of frame)",
                bestArea,
                (bestArea / imageArea) * 100.0);
        } else {
            logger_->warn("PageDetector found no valid quadrilateral document boundary");
        }
    }

    return bestQuad;
}

}  // namespace scanner
