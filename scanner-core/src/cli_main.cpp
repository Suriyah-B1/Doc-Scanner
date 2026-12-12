#include "pipeline.hpp"

#include <filesystem>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>
#include <string>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: scanner <input_image> <output_dir> [--method=sauvola|niblack]\n";
        return 1;
    }

    const fs::path inputPath(argv[1]);
    const fs::path outputDir(argv[2]);

    scanner::PipelineConfig config;
    for (int i = 3; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg == "--method=niblack") {
            config.thresholdMethod = scanner::ThresholdMethod::NIBLACK;
        } else if (arg == "--method=sauvola") {
            config.thresholdMethod = scanner::ThresholdMethod::SAUVOLA;
        } else if (arg == "--skip-blur-check") {
            config.enforceBlurCheck = false;
        }
    }

    auto logger = spdlog::stdout_color_mt("scanner_cli");
    logger->set_level(spdlog::level::info);

    const cv::Mat input = cv::imread(inputPath.string(), cv::IMREAD_COLOR);
    if (input.empty()) {
        logger->error("Failed to read input image: {}", inputPath.string());
        return 2;
    }

    std::error_code ec;
    fs::create_directories(outputDir, ec);
    if (ec) {
        logger->error("Failed to create output directory {}: {}", outputDir.string(), ec.message());
        return 3;
    }

    const scanner::DocumentPipeline pipeline =
        scanner::DocumentPipeline::createDefault(config, logger);
    const scanner::ScanResult result = pipeline.process(input);

    if (!result.success) {
        logger->error("Pipeline failed: {} (blurScore={:.2f})", result.error, result.blurScore);
        return 4;
    }

    // Save annotated corner overlay, rectified page, and final binary document
    cv::Mat overlay = input.clone();
    for (std::size_t i = 0; i < result.corners.size(); ++i) {
        const auto& p1 = result.corners[i];
        const auto& p2 = result.corners[(i + 1) % result.corners.size()];
        cv::line(overlay, p1, p2, cv::Scalar(16, 185, 129), 3, cv::LINE_AA);
        cv::circle(overlay, p1, 8, cv::Scalar(245, 158, 11), cv::FILLED);
    }

    cv::imwrite((outputDir / "01_detected_corners.png").string(), overlay);
    cv::imwrite((outputDir / "02_warped_page.png").string(), result.warpedImage);
    cv::imwrite((outputDir / "03_binary_scan.png").string(), result.binaryImage);

    logger->info(
        "Scan succeeded: format={} size={}x{} blur={:.2f} time={:.2f}ms",
        scanner::toString(result.detectedFormat),
        result.normalizedSize.width,
        result.normalizedSize.height,
        result.blurScore,
        result.processingTimeMs);

    return 0;
}
