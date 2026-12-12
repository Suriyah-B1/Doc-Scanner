#include "pipeline.hpp"
#include "synthetic_generator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool isImageExtension(const fs::path& p) {
    const std::string ext = p.extension().string();
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".tif" ||
           ext == ".tiff";
}

double computeMeanCornerError(
    const std::vector<cv::Point2f>& detected,
    const std::vector<cv::Point2f>& groundTruth) {
    if (detected.size() != 4 || groundTruth.size() != 4) {
        return 0.0;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        const double dx = static_cast<double>(detected[i].x - groundTruth[i].x);
        const double dy = static_cast<double>(detected[i].y - groundTruth[i].y);
        sum += std::hypot(dx, dy);
    }
    return sum / 4.0;
}

}  // namespace

int main(int argc, char** argv) {
    const fs::path assetsRoot = (argc >= 2) ? fs::path(argv[1]) : fs::path("assets");
    const fs::path reportPath = (argc >= 3) ? fs::path(argv[2]) : fs::path("benchmark_report.json");

    auto logger = spdlog::stdout_color_mt("scanner_benchmark");
    logger->set_level(spdlog::level::warn);

    const scanner::DocumentPipeline pipeline =
        scanner::DocumentPipeline::createDefault(scanner::PipelineConfig{}, logger);

    int imagesTested = 0;
    int detections = 0;
    int failures = 0;
    int blurRejections = 0;
    double cornerErrorSum = 0.0;
    int cornerErrorCount = 0;
    double processingMsSum = 0.0;

    // Load real-world dataset images if present across category directories
    const std::vector<std::string> categories = {
        "receipts",
        "shadows",
        "wrinkled_pages",
        "printed_text",
        "low_light",
        "angled_captures",
        "synthetic"};

    for (const auto& category : categories) {
        const fs::path dir = assetsRoot / category;
        if (!fs::exists(dir) || !fs::is_directory(dir)) {
            continue;
        }
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (!entry.is_regular_file() || !isImageExtension(entry.path())) {
                continue;
            }
            const cv::Mat img = cv::imread(entry.path().string(), cv::IMREAD_COLOR);
            if (img.empty()) {
                continue;
            }
            ++imagesTested;
            const scanner::ScanResult res = pipeline.process(img);
            processingMsSum += res.processingTimeMs;
            if (res.success) {
                ++detections;
            } else {
                ++failures;
                if (res.error.find("sharpness") != std::string::npos) {
                    ++blurRejections;
                }
            }
        }
    }

    // Always run 12 deterministic synthetic regression cases if no external images exist
    // (or append synthetic validation to guarantee measurable corner error & warp accuracy)
    const scanner::SyntheticGenerator generator;
    for (uint32_t seed = 1; seed <= 12; ++seed) {
        scanner::SyntheticOptions opts;
        opts.seed = seed * 17U;
        opts.maxRotationDeg = 18.0;
        opts.perspectiveJitterRatio = 0.08;
        opts.addLightingGradient = true;
        opts.addShadowMask = (seed % 2 == 0);
        opts.gaussianBlurSigma = (seed == 12) ? 3.5 : 0.0;  // 1 blurry negative control

        const scanner::SyntheticSample sample = generator.generate(opts);
        ++imagesTested;

        const scanner::ScanResult res = pipeline.process(sample.capturedImage);
        processingMsSum += res.processingTimeMs;

        if (res.success) {
            ++detections;
            cornerErrorSum += computeMeanCornerError(res.corners, sample.groundTruthCorners);
            ++cornerErrorCount;
        } else {
            ++failures;
            if (res.error.find("sharpness") != std::string::npos) {
                ++blurRejections;
            }
        }
    }

    const double avgCornerError =
        (cornerErrorCount > 0) ? (cornerErrorSum / static_cast<double>(cornerErrorCount)) : 0.0;
    const double avgProcessingMs =
        (imagesTested > 0) ? (processingMsSum / static_cast<double>(imagesTested)) : 0.0;
    const double detectionRate =
        (imagesTested > 0) ? (static_cast<double>(detections) / static_cast<double>(imagesTested)) : 0.0;
    const double blurRejectionRate =
        (imagesTested > 0) ? (static_cast<double>(blurRejections) / static_cast<double>(imagesTested)) : 0.0;

    std::ofstream out(reportPath);
    out << "{\n"
        << "  \"images_tested\": " << imagesTested << ",\n"
        << "  \"detections\": " << detections << ",\n"
        << "  \"failures\": " << failures << ",\n"
        << "  \"detection_rate\": " << detectionRate << ",\n"
        << "  \"blur_rejection_rate\": " << blurRejectionRate << ",\n"
        << "  \"avg_corner_error\": " << avgCornerError << ",\n"
        << "  \"avg_processing_ms\": " << avgProcessingMs << "\n"
        << "}\n";

    std::cout << "Benchmark completed: images_tested=" << imagesTested
              << " detections=" << detections
              << " failures=" << failures
              << " avg_corner_error=" << avgCornerError
              << " avg_processing_ms=" << avgProcessingMs << "\n";

    return 0;
}
