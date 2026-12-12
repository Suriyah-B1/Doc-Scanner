#include "blur_detector.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace {

cv::Mat buildSharpCheckerboard(int size = 512, int cell = 32) {
    cv::Mat img(size, size, CV_8UC1, cv::Scalar(240));
    for (int r = 0; r < size; r += cell) {
        for (int c = 0; c < size; c += cell) {
            if (((r / cell) + (c / cell)) % 2 == 0) {
                cv::rectangle(img, cv::Rect(c, r, cell, cell), cv::Scalar(20), cv::FILLED);
            }
        }
    }
    return img;
}

TEST(BlurDetectorTest, SharpImageExceedsThreshold) {
    const cv::Mat sharp = buildSharpCheckerboard();
    const scanner::BlurDetector detector({100.0, 3});

    const double score = detector.computeSharpness(sharp);
    EXPECT_GT(score, 100.0);
    EXPECT_TRUE(detector.isSharpEnough(sharp));
    EXPECT_EQ(detector.assessQuality(sharp), scanner::FrameQuality::ACCEPTED);
}

TEST(BlurDetectorTest, BlurredImageFallsBelowThreshold) {
    const cv::Mat sharp = buildSharpCheckerboard();
    cv::Mat blurry;
    cv::GaussianBlur(sharp, blurry, cv::Size(21, 21), 6.0);

    const scanner::BlurDetector detector({100.0, 3});
    const double sharpScore = detector.computeSharpness(sharp);
    const double blurryScore = detector.computeSharpness(blurry);

    EXPECT_LT(blurryScore, sharpScore * 0.2);
    EXPECT_FALSE(detector.isSharpEnough(blurry));
    EXPECT_EQ(detector.assessQuality(blurry), scanner::FrameQuality::TOO_BLURRY);
}

TEST(BlurDetectorTest, HandlesBgrInputAndRejectsEmptyImage) {
    const cv::Mat sharpGray = buildSharpCheckerboard();
    cv::Mat sharpBgr;
    cv::cvtColor(sharpGray, sharpBgr, cv::COLOR_GRAY2BGR);

    const scanner::BlurDetector detector;
    EXPECT_NEAR(detector.computeSharpness(sharpGray), detector.computeSharpness(sharpBgr), 1e-6);

    const cv::Mat empty;
    EXPECT_THROW(static_cast<void>(detector.computeSharpness(empty)), std::invalid_argument);
}

}  // namespace
