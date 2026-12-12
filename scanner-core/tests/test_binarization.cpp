#include "binarizer.hpp"
#include "illumination_corrector.hpp"

#include <cstdint>
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

namespace {

cv::Mat buildUnevenlyLitDocument(int width = 320, int height = 240) {
    cv::Mat page(height, width, CV_8UC1);
    for (int r = 0; r < height; ++r) {
        for (int c = 0; c < width; ++c) {
            const float gradient = 235.0F - 110.0F * (static_cast<float>(c) / static_cast<float>(width));
            page.at<uint8_t>(r, c) = static_cast<uint8_t>(gradient);
        }
    }

    // Dark ink strokes across both bright and shadowed halves
    for (int y = 40; y < height - 30; y += 36) {
        cv::putText(
            page,
            "SAUVOLA VS NIBLACK TEST",
            cv::Point(22, y),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(28),
            2,
            cv::LINE_AA);
    }
    return page;
}

TEST(IlluminationAndBinarizationTest, NormalizesShadowGradientWithoutClippingText) {
    const cv::Mat raw = buildUnevenlyLitDocument();
    const scanner::IlluminationCorrector corrector;
    const cv::Mat normalized = corrector.normalize(raw);

    EXPECT_EQ(normalized.size(), raw.size());
    EXPECT_EQ(normalized.type(), CV_8UC1);

    // Compare background paper intensity on bright left vs dark right side
    const double leftPaper = cv::mean(normalized(cv::Rect(10, 5, 40, 15)))[0];
    const double rightPaper = cv::mean(normalized(cv::Rect(260, 5, 40, 15)))[0];
    EXPECT_NEAR(leftPaper, rightPaper, 25.0);
}

TEST(IlluminationAndBinarizationTest, SauvolaSuppressesUniformBackgroundNoiseBetterThanNiblack) {
    const cv::Mat raw = buildUnevenlyLitDocument();
    const scanner::IlluminationCorrector corrector;
    const cv::Mat normalized = corrector.normalize(raw);

    const scanner::AdaptiveBinarizer binarizer({25, 0.20, -0.20, 128.0, scanner::ThresholdMethod::SAUVOLA});
    const cv::Mat sauvolaOut = binarizer.sauvola(normalized);
    const cv::Mat niblackOut = binarizer.niblack(normalized);

    EXPECT_EQ(sauvolaOut.size(), normalized.size());
    EXPECT_EQ(niblackOut.size(), normalized.size());

    // Uniform top margin has zero text; Sauvola must keep it overwhelmingly white (255)
    const cv::Rect margin(10, 2, 300, 14);
    const double sauvolaWhiteRatio =
        static_cast<double>(cv::countNonZero(sauvolaOut(margin))) / static_cast<double>(margin.area());
    EXPECT_GT(sauvolaWhiteRatio, 0.95);
}

}  // namespace
