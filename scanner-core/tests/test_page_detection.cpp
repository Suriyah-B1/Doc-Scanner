#include "page_detector.hpp"
#include "synthetic_generator.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

namespace {

TEST(CornerOrderingTest, OrdersRotatedAndSkewedQuadsClockwiseFromTopLeft) {
    const std::vector<cv::Point2f> scrambled = {
        {540.0F, 610.0F},  // BR
        {120.0F, 580.0F},  // BL
        {510.0F, 140.0F},  // TR
        {95.0F, 175.0F}    // TL
    };

    const auto ordered = scanner::orderCornersClockwise(scrambled);
    ASSERT_EQ(ordered.size(), 4U);

    EXPECT_FLOAT_EQ(ordered[0].x, 95.0F);
    EXPECT_FLOAT_EQ(ordered[0].y, 175.0F);
    EXPECT_FLOAT_EQ(ordered[1].x, 510.0F);
    EXPECT_FLOAT_EQ(ordered[1].y, 140.0F);
    EXPECT_FLOAT_EQ(ordered[2].x, 540.0F);
    EXPECT_FLOAT_EQ(ordered[2].y, 610.0F);
    EXPECT_FLOAT_EQ(ordered[3].x, 120.0F);
    EXPECT_FLOAT_EQ(ordered[3].y, 580.0F);
}

TEST(CornerOrderingTest, RejectsDuplicateAndNonConvexQuads) {
    const std::vector<cv::Point2f> duplicates = {
        {0.0F, 0.0F},
        {100.0F, 0.0F},
        {100.0F, 0.0F},
        {0.0F, 100.0F}};
    EXPECT_THROW(static_cast<void>(scanner::orderCornersClockwise(duplicates)), std::invalid_argument);

    // Concave arrowhead quad
    const std::vector<cv::Point2f> concave = {
        {0.0F, 0.0F},
        {200.0F, 0.0F},
        {60.0F, 60.0F},
        {0.0F, 200.0F}};
    EXPECT_THROW(static_cast<void>(scanner::orderCornersClockwise(concave)), std::invalid_argument);
}

TEST(PageSizeEstimatorTest, IdentifiesA4AndLetterFormatsAt300Dpi) {
    const scanner::PageSizeEstimator estimator(300, 0.10);

    const std::vector<cv::Point2f> a4Portrait = {
        {0.0F, 0.0F},
        {210.0F, 0.0F},
        {210.0F, 297.0F},
        {0.0F, 297.0F}};
    const auto a4Est = estimator.estimate(a4Portrait);
    EXPECT_EQ(a4Est.format, scanner::PageFormat::A4_PORTRAIT);
    EXPECT_EQ(a4Est.size, cv::Size(2480, 3508));

    const std::vector<cv::Point2f> letterLandscape = {
        {0.0F, 0.0F},
        {1100.0F, 0.0F},
        {1100.0F, 850.0F},
        {0.0F, 850.0F}};
    const auto letterEst = estimator.estimate(letterLandscape);
    EXPECT_EQ(letterEst.format, scanner::PageFormat::LETTER_LANDSCAPE);
    EXPECT_EQ(letterEst.size, cv::Size(3300, 2550));
}

TEST(PageDetectorTest, DetectsSyntheticPerspectiveDocument) {
    const scanner::SyntheticGenerator gen;
    scanner::SyntheticOptions opts;
    opts.seed = 101U;
    opts.maxRotationDeg = 15.0;
    opts.perspectiveJitterRatio = 0.05;
    const auto sample = gen.generate(opts);

    const scanner::PageDetector detector;
    const auto detected = detector.detectPage(sample.capturedImage);
    ASSERT_TRUE(detected.has_value());
    ASSERT_EQ(detected->size(), 4U);

    double meanErr = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        meanErr += std::hypot(
            (*detected)[i].x - sample.groundTruthCorners[i].x,
            (*detected)[i].y - sample.groundTruthCorners[i].y);
    }
    meanErr /= 4.0;
    EXPECT_LT(meanErr, 3.0);
}

}  // namespace
