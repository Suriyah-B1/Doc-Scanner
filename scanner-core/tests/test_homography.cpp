#include "homography_solver.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <vector>

namespace {

TEST(HomographySolverTest, SolvesAndWarpsPerspectiveDocumentAccurately) {
    const scanner::HomographySolver solver;
    const std::vector<cv::Point2f> srcCorners = {
        {140.0F, 110.0F},
        {520.0F, 145.0F},
        {560.0F, 680.0F},
        {100.0F, 650.0F}};
    const cv::Size dstSize(400, 560);

    const cv::Mat H = solver.solve(srcCorners, dstSize);
    ASSERT_EQ(H.rows, 3);
    ASSERT_EQ(H.cols, 3);
    EXPECT_GT(std::abs(cv::determinant(H)), 1e-6);

    // Reproject source corners and verify sub-pixel accuracy
    std::vector<cv::Point2f> projected;
    cv::perspectiveTransform(srcCorners, projected, H);
    const std::vector<cv::Point2f> expected = {
        {0.0F, 0.0F},
        {399.0F, 0.0F},
        {399.0F, 559.0F},
        {0.0F, 559.0F}};

    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(projected[i].x, expected[i].x, 1e-2);
        EXPECT_NEAR(projected[i].y, expected[i].y, 1e-2);
    }

    cv::Mat srcImg(800, 700, CV_8UC3, cv::Scalar(30, 30, 30));
    const cv::Mat warped = solver.warp(srcImg, H, dstSize);
    EXPECT_EQ(warped.size(), dstSize);
}

TEST(HomographySolverTest, ThrowsOnCollinearCornersOrSingularMatrix) {
    const scanner::HomographySolver solver;
    const std::vector<cv::Point2f> collinear = {
        {0.0F, 0.0F},
        {100.0F, 100.0F},
        {200.0F, 200.0F},
        {50.0F, 300.0F}};

    EXPECT_THROW(
        static_cast<void>(solver.solve(collinear, cv::Size(200, 300))),
        std::invalid_argument);

    const cv::Mat singular = cv::Mat::zeros(3, 3, CV_64F);
    const cv::Mat dummy(64, 64, CV_8UC1, cv::Scalar(128));
    EXPECT_THROW(
        static_cast<void>(solver.warp(dummy, singular, cv::Size(64, 64))),
        std::invalid_argument);
}

}  // namespace
