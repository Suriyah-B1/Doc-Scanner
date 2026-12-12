#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <spdlog/logger.h>
#include <string>
#include <vector>

namespace scanner {

/**
 * @brief Discrete focus quality classification for an input document frame.
 */
enum class FrameQuality {
    ACCEPTED,
    TOO_BLURRY
};

/**
 * @brief Standard physical document formats supported for aspect-ratio normalization.
 */
enum class PageFormat {
    A4_PORTRAIT,
    A4_LANDSCAPE,
    LETTER_PORTRAIT,
    LETTER_LANDSCAPE,
    UNKNOWN
};

/**
 * @brief Supported local adaptive binarization algorithms.
 */
enum class ThresholdMethod {
    SAUVOLA,
    NIBLACK
};

/**
 * @brief Aggregated output returned by DocumentPipeline::process().
 */
struct ScanResult {
    bool success{false};
    cv::Mat warpedImage;
    cv::Mat binaryImage;

    double blurScore{0.0};
    std::vector<cv::Point2f> corners;
    PageFormat detectedFormat{PageFormat::UNKNOWN};
    cv::Size normalizedSize{};
    double processingTimeMs{0.0};

    std::string error;
};

/**
 * @brief Helper returning a human-readable string for PageFormat.
 */
[[nodiscard]] inline std::string toString(PageFormat format) {
    switch (format) {
        case PageFormat::A4_PORTRAIT:
            return "A4_PORTRAIT";
        case PageFormat::A4_LANDSCAPE:
            return "A4_LANDSCAPE";
        case PageFormat::LETTER_PORTRAIT:
            return "LETTER_PORTRAIT";
        case PageFormat::LETTER_LANDSCAPE:
            return "LETTER_LANDSCAPE";
        case PageFormat::UNKNOWN:
        default:
            return "UNKNOWN";
    }
}

/**
 * @brief Shared optional logger alias injected into pipeline stages.
 */
using LoggerPtr = std::shared_ptr<spdlog::logger>;

}  // namespace scanner
