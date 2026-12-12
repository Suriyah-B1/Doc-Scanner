#pragma once

#include "binarizer.hpp"
#include "blur_detector.hpp"
#include "homography_solver.hpp"
#include "illumination_corrector.hpp"
#include "page_detector.hpp"
#include "types.hpp"

#include <memory>
#include <opencv2/core.hpp>

namespace scanner {

/**
 * @brief Pipeline-level orchestration options.
 */
struct PipelineConfig {
    bool enforceBlurCheck{true};
    ThresholdMethod thresholdMethod{ThresholdMethod::SAUVOLA};
    PageFormat forcedFormat{PageFormat::UNKNOWN};
    int targetDpi{300};
};

/**
 * @brief End-to-end offline Stage 1 document scanning pipeline.
 *
 * Flow:
 *   Input -> Blur Check -> Page Detection -> Corner Ordering ->
 *   Page Size Estimation -> Homography Solve -> Perspective Warp ->
 *   Illumination Correction -> Adaptive Binarization -> ScanResult
 *
 * Thread-safe when injected stage instances are stateless / const-correct.
 */
class DocumentPipeline {
public:
    DocumentPipeline(
        std::shared_ptr<const IBlurDetector> blurDetector,
        std::shared_ptr<const IPageDetector> pageDetector,
        std::shared_ptr<const IHomographySolver> homographySolver,
        std::shared_ptr<const IIlluminationCorrector> illuminationCorrector,
        std::shared_ptr<const IAdaptiveBinarizer> binarizer,
        PipelineConfig config = {},
        LoggerPtr logger = nullptr);

    /**
     * @brief Convenience factory constructing default production stages.
     */
    [[nodiscard]] static DocumentPipeline createDefault(
        PipelineConfig config = {},
        LoggerPtr logger = nullptr);

    [[nodiscard]] ScanResult process(const cv::Mat& image) const;

private:
    std::shared_ptr<const IBlurDetector> blurDetector_;
    std::shared_ptr<const IPageDetector> pageDetector_;
    std::shared_ptr<const IHomographySolver> homographySolver_;
    std::shared_ptr<const IIlluminationCorrector> illuminationCorrector_;
    std::shared_ptr<const IAdaptiveBinarizer> binarizer_;
    PageSizeEstimator sizeEstimator_;
    PipelineConfig config_;
    LoggerPtr logger_;
};

}  // namespace scanner
