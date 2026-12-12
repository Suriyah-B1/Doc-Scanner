#include "synthetic_generator.hpp"

#include <cmath>
#include <opencv2/imgproc.hpp>
#include <random>

namespace scanner {

namespace {

cv::Mat renderSyntheticSheet(const cv::Size& size) {
    cv::Mat page(size, CV_8UC3, cv::Scalar(246, 245, 240));

    // Crisp outer page border rule and header block
    cv::rectangle(page, cv::Rect(32, 32, size.width - 64, size.height - 64), cv::Scalar(215, 212, 205), 2);
    cv::rectangle(page, cv::Rect(56, 62, size.width - 112, 54), cv::Scalar(34, 38, 46), cv::FILLED);
    cv::putText(
        page,
        "TECHNICAL SPECIFICATION // DOC-014",
        cv::Point(74, 98),
        cv::FONT_HERSHEY_SIMPLEX,
        0.72,
        cv::Scalar(246, 245, 240),
        2,
        cv::LINE_AA);

    // Dense body text lines and structured tabular rules for realistic edge energy
    int y = 164;
    for (int block = 0; block < 14 && y < size.height - 120; ++block) {
        const int lineWidth = (block % 4 == 3) ? (size.width - 240) : (size.width - 120);
        cv::putText(
            page,
            "Section item verification and projective grid alignment check.",
            cv::Point(58, y),
            cv::FONT_HERSHEY_SIMPLEX,
            0.52,
            cv::Scalar(32, 35, 40),
            1,
            cv::LINE_AA);
        cv::line(
            page,
            cv::Point(58, y + 14),
            cv::Point(58 + lineWidth, y + 14),
            cv::Scalar(160, 162, 168),
            1);
        y += 44;
    }

    // Bottom stamp / barcode block
    cv::rectangle(
        page,
        cv::Rect(58, size.height - 108, 180, 44),
        cv::Scalar(40, 44, 52),
        2);
    for (int x = 70; x < 226; x += 7) {
        const int w = (x % 14 == 0) ? 3 : 1;
        cv::line(
            page,
            cv::Point(x, size.height - 100),
            cv::Point(x, size.height - 72),
            cv::Scalar(30, 32, 38),
            w);
    }

    return page;
}

}  // namespace

SyntheticSample SyntheticGenerator::generate(const SyntheticOptions& options) const {
    std::mt19937 rng(options.seed);
    std::uniform_real_distribution<double> rotDist(-options.maxRotationDeg, options.maxRotationDeg);
    std::uniform_real_distribution<double> jitterDist(
        -options.perspectiveJitterRatio,
        options.perspectiveJitterRatio);

    SyntheticSample sample;
    sample.cleanDocument = renderSyntheticSheet(options.documentBaseSize);

    const float docW = static_cast<float>(options.documentBaseSize.width);
    const float docH = static_cast<float>(options.documentBaseSize.height);
    sample.destinationCorners = {
        {0.0F, 0.0F},
        {docW - 1.0F, 0.0F},
        {docW - 1.0F, docH - 1.0F},
        {0.0F, docH - 1.0F}};

    // Center rotated + perspective-jittered quad inside canvasSize
    const double cx = 0.5 * static_cast<double>(options.canvasSize.width);
    const double cy = 0.5 * static_cast<double>(options.canvasSize.height);
    const double angleRad = rotDist(rng) * (3.14159265358979323846 / 180.0);
    const double cosA = std::cos(angleRad);
    const double sinA = std::sin(angleRad);

    // Scale document slightly down so rotated + tilted corners remain comfortably inside frame
    const double fitScale = std::min(
        (0.68 * options.canvasSize.width) / docW,
        (0.68 * options.canvasSize.height) / docH);

    const std::vector<cv::Point2f> localCentered = {
        {static_cast<float>(-0.5 * docW * fitScale), static_cast<float>(-0.5 * docH * fitScale)},
        {static_cast<float>(0.5 * docW * fitScale), static_cast<float>(-0.5 * docH * fitScale)},
        {static_cast<float>(0.5 * docW * fitScale), static_cast<float>(0.5 * docH * fitScale)},
        {static_cast<float>(-0.5 * docW * fitScale), static_cast<float>(0.5 * docH * fitScale)}};

    sample.groundTruthCorners.reserve(4);
    for (const auto& lp : localCentered) {
        const double rx = lp.x * cosA - lp.y * sinA;
        const double ry = lp.x * sinA + lp.y * cosA;
        const double jx = jitterDist(rng) * docW * fitScale;
        const double jy = jitterDist(rng) * docH * fitScale;
        sample.groundTruthCorners.emplace_back(
            static_cast<float>(cx + rx + jx),
            static_cast<float>(cy + ry + jy));
    }

    // Forward homography mapping cleanDocument -> capturedImage
    const cv::Mat forwardH = cv::getPerspectiveTransform(
        sample.destinationCorners,
        sample.groundTruthCorners);

    // Inverse ground truth mapping capturedImage -> cleanDocument
    sample.groundTruthHomography = cv::getPerspectiveTransform(
        sample.groundTruthCorners,
        sample.destinationCorners);

    // Dark textured desk background for strong page-boundary contrast
    cv::Mat scene(options.canvasSize, CV_8UC3, cv::Scalar(34, 38, 44));
    cv::Mat warpedDoc;
    cv::warpPerspective(
        sample.cleanDocument,
        warpedDoc,
        forwardH,
        options.canvasSize,
        cv::INTER_LINEAR,
        cv::BORDER_CONSTANT,
        cv::Scalar(0, 0, 0));

    // Create binary polygon mask for clean compositing onto desk background
    cv::Mat mask = cv::Mat::zeros(options.canvasSize, CV_8UC1);
    std::vector<cv::Point> polyPts;
    polyPts.reserve(4);
    for (const auto& pt : sample.groundTruthCorners) {
        polyPts.emplace_back(static_cast<int>(std::lround(pt.x)), static_cast<int>(std::lround(pt.y)));
    }
    cv::fillConvexPoly(mask, polyPts, cv::Scalar(255));
    warpedDoc.copyTo(scene, mask);

    // Optional multiplicative directional lighting gradient
    if (options.addLightingGradient) {
        cv::Mat gainField(options.canvasSize, CV_32FC3);
        for (int r = 0; r < options.canvasSize.height; ++r) {
            const float ny = static_cast<float>(r) / static_cast<float>(options.canvasSize.height);
            cv::Vec3f* row = gainField.ptr<cv::Vec3f>(r);
            for (int c = 0; c < options.canvasSize.width; ++c) {
                const float nx = static_cast<float>(c) / static_cast<float>(options.canvasSize.width);
                const float g = 0.72F + 0.35F * (1.0F - 0.65F * nx - 0.35F * ny);
                row[c] = cv::Vec3f(g, g, g);
            }
        }
        cv::Mat sceneF;
        scene.convertTo(sceneF, CV_32FC3);
        cv::multiply(sceneF, gainField, sceneF);
        sceneF.convertTo(scene, CV_8UC3);
    }

    // Optional soft elliptical cast shadow across the document
    if (options.addShadowMask) {
        cv::Mat shadowMask(options.canvasSize, CV_32FC1, cv::Scalar(1.0F));
        cv::ellipse(
            shadowMask,
            cv::Point(static_cast<int>(cx + 0.14 * options.canvasSize.width), static_cast<int>(cy + 0.10 * options.canvasSize.height)),
            cv::Size(options.canvasSize.width / 4, options.canvasSize.height / 3),
            -25.0,
            0.0,
            360.0,
            cv::Scalar(0.55F),
            cv::FILLED);
        cv::GaussianBlur(shadowMask, shadowMask, cv::Size(81, 81), 28.0);

        cv::Mat shadow3;
        cv::cvtColor(shadowMask, shadow3, cv::COLOR_GRAY2BGR);
        cv::Mat sceneF;
        scene.convertTo(sceneF, CV_32FC3);
        cv::multiply(sceneF, shadow3, sceneF);
        sceneF.convertTo(scene, CV_8UC3);
    }

    if (options.gaussianBlurSigma > 0.0) {
        const int k = std::max(3, static_cast<int>(std::ceil(options.gaussianBlurSigma * 6.0)) | 1);
        cv::GaussianBlur(scene, scene, cv::Size(k, k), options.gaussianBlurSigma);
    }

    sample.capturedImage = std::move(scene);
    return sample;
}

}  // namespace scanner
