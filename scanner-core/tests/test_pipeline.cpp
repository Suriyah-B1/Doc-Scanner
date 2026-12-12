#include "pipeline.hpp"
#include "synthetic_generator.hpp"

#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <opencv2/core.hpp>

namespace {

TEST(DocumentPipelineRegressionTest, SyntheticPagesMeetCornerAndReprojectionAccuracyBudgets) {
    const scanner::SyntheticGenerator generator;
    scanner::PipelineConfig cfg;
    cfg.targetDpi = 150;  // Fast, high-resolution canonical warp for automated tests
    const scanner::DocumentPipeline pipeline = scanner::DocumentPipeline::createDefault(cfg);

    for (uint32_t seed : {11U, 29U, 47U, 83U}) {
        scanner::SyntheticOptions opts;
        opts.seed = seed;
        opts.maxRotationDeg = 20.0;
        opts.perspectiveJitterRatio = 0.08;
        opts.addLightingGradient = true;
        opts.addShadowMask = true;
        opts.gaussianBlurSigma = 0.0;

        const scanner::SyntheticSample sample = generator.generate(opts);
        const scanner::ScanResult result = pipeline.process(sample.capturedImage);

        ASSERT_TRUE(result.success) << "Failed on seed " << seed << ": " << result.error;
        ASSERT_EQ(result.corners.size(), 4U);
        EXPECT_FALSE(result.warpedImage.empty());
        EXPECT_FALSE(result.binaryImage.empty());
        EXPECT_EQ(result.detectedFormat, scanner::PageFormat::A4_PORTRAIT);

        // Validate Stage 1.9 corner error < 3 px
        double meanCornerErr = 0.0;
        for (std::size_t i = 0; i < 4; ++i) {
            meanCornerErr += std::hypot(
                result.corners[i].x - sample.groundTruthCorners[i].x,
                result.corners[i].y - sample.groundTruthCorners[i].y);
        }
        meanCornerErr /= 4.0;
        EXPECT_LT(meanCornerErr, 3.0) << "Seed " << seed;

        // Validate Stage 1.9 homography reprojection error < 2 px in canonical space
        const scanner::HomographySolver solver;
        const cv::Mat estH = solver.solve(result.corners, sample.cleanDocument.size());
        std::vector<cv::Point2f> estProjected;
        cv::perspectiveTransform(sample.groundTruthCorners, estProjected, estH);

        double meanReprojErr = 0.0;
        for (std::size_t i = 0; i < 4; ++i) {
            meanReprojErr += std::hypot(
                estProjected[i].x - sample.destinationCorners[i].x,
                estProjected[i].y - sample.destinationCorners[i].y);
        }
        meanReprojErr /= 4.0;
        EXPECT_LT(meanReprojErr, 2.0) << "Seed " << seed;
    }
}

TEST(DocumentPipelineRegressionTest, RejectsSeverelyBlurredCapture) {
    const scanner::SyntheticGenerator generator;
    scanner::SyntheticOptions opts;
    opts.seed = 99U;
    opts.gaussianBlurSigma = 5.5;

    const scanner::SyntheticSample sample = generator.generate(opts);
    const scanner::DocumentPipeline pipeline = scanner::DocumentPipeline::createDefault();
    const scanner::ScanResult result = pipeline.process(sample.capturedImage);

    EXPECT_FALSE(result.success);
    EXPECT_LT(result.blurScore, 100.0);
}

}  // namespace
