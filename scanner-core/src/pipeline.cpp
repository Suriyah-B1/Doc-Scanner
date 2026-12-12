#include "pipeline.hpp"

#include <chrono>
#include <stdexcept>

namespace scanner {

DocumentPipeline::DocumentPipeline(
    std::shared_ptr<const IBlurDetector> blurDetector,
    std::shared_ptr<const IPageDetector> pageDetector,
    std::shared_ptr<const IHomographySolver> homographySolver,
    std::shared_ptr<const IIlluminationCorrector> illuminationCorrector,
    std::shared_ptr<const IAdaptiveBinarizer> binarizer,
    PipelineConfig config,
    LoggerPtr logger)
    : blurDetector_(std::move(blurDetector)),
      pageDetector_(std::move(pageDetector)),
      homographySolver_(std::move(homographySolver)),
      illuminationCorrector_(std::move(illuminationCorrector)),
      binarizer_(std::move(binarizer)),
      sizeEstimator_(config.targetDpi),
      config_(config),
      logger_(std::move(logger)) {
    if (!blurDetector_ || !pageDetector_ || !homographySolver_ ||
        !illuminationCorrector_ || !binarizer_) {
        throw std::invalid_argument("DocumentPipeline: all pipeline stage dependencies must be non-null");
    }
}

DocumentPipeline DocumentPipeline::createDefault(PipelineConfig config, LoggerPtr logger) {
    return DocumentPipeline(
        std::make_shared<BlurDetector>(BlurDetectorConfig{}, logger),
        std::make_shared<PageDetector>(PageDetectorConfig{}, logger),
        std::make_shared<HomographySolver>(HomographyConfig{}, logger),
        std::make_shared<IlluminationCorrector>(IlluminationConfig{}, logger),
        std::make_shared<AdaptiveBinarizer>(BinarizerConfig{}, logger),
        config,
        logger);
}

ScanResult DocumentPipeline::process(const cv::Mat& image) const {
    const auto start = std::chrono::steady_clock::now();
    ScanResult result;

    if (image.empty()) {
        result.error = "Input image is empty";
        return result;
    }

    try {
        // Stage 1.1: Blur Detection
        result.blurScore = blurDetector_->computeSharpness(image);
        if (config_.enforceBlurCheck && !blurDetector_->isSharpEnough(image)) {
            result.error = "Frame rejected: image sharpness below minimum threshold";
            const auto elapsed = std::chrono::steady_clock::now() - start;
            result.processingTimeMs =
                std::chrono::duration<double, std::milli>(elapsed).count();
            return result;
        }

        // Stage 1.2 & 1.3: Page Detection + Clockwise Corner Ordering
        const auto maybeCorners = pageDetector_->detectPage(image);
        if (!maybeCorners.has_value()) {
            result.error = "Page boundary not detected";
            const auto elapsed = std::chrono::steady_clock::now() - start;
            result.processingTimeMs =
                std::chrono::duration<double, std::milli>(elapsed).count();
            return result;
        }
        result.corners = orderCornersClockwise(*maybeCorners);

        // Stage 1.5: Aspect Ratio & Canonical Size Normalization
        cv::Size targetSize;
        if (config_.forcedFormat != PageFormat::UNKNOWN) {
            result.detectedFormat = config_.forcedFormat;
            targetSize = sizeEstimator_.standardSizeFor(config_.forcedFormat);
        } else {
            const auto estimate = sizeEstimator_.estimate(result.corners);
            result.detectedFormat = estimate.format;
            targetSize = estimate.size;
        }
        result.normalizedSize = targetSize;

        // Stage 1.4: Homography Solve & Perspective Warp
        const cv::Mat H = homographySolver_->solve(result.corners, targetSize);
        result.warpedImage = homographySolver_->warp(image, H, targetSize);

        // Stage 1.6: Illumination & Shadow Normalization
        const cv::Mat illuminated = illuminationCorrector_->normalize(result.warpedImage);

        // Stage 1.7: Adaptive Binarization (Sauvola or Niblack)
        result.binaryImage = binarizer_->binarize(illuminated, config_.thresholdMethod);

        result.success = true;
    } catch (const std::exception& ex) {
        result.success = false;
        result.error = ex.what();
        if (logger_) {
            logger_->error("DocumentPipeline::process failed: {}", ex.what());
        }
    }

    const auto elapsed = std::chrono::steady_clock::now() - start;
    result.processingTimeMs =
        std::chrono::duration<double, std::milli>(elapsed).count();
    return result;
}

}  // namespace scanner
