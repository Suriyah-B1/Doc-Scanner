# Scanner Core — Stage 1 Offline Document Vision Pipeline (C++17 / OpenCV 4.x)

Modular, offline-first C++17 computer vision library designed for mobile embedding (Android NDK / iOS Objective-C++).

## Architecture Diagram (Mermaid)

```mermaid
flowchart TD
    A["Input cv::Mat (BGR / Gray)"] --> B["Stage 1.1: BlurDetector\nVar(Laplacian(gray)) >= threshold"]
    B -->|TOO_BLURRY| Z["ScanResult { success: false }"]
    B -->|ACCEPTED| C["Stage 1.2: PageDetector\nGaussian -> Canny -> Morph Close -> approxPolyDP"]
    C -->|No 4-corner convex quad| Z
    C -->|Quad Found| D["Stage 1.3: orderCornersClockwise\n[TL, TR, BR, BL]"]
    D --> E["Stage 1.5: PageSizeEstimator\nA4 / Letter @300 DPI or Aspect Fallback"]
    E --> F["Stage 1.4: HomographySolver::solve\ngetPerspectiveTransform + det/invert checks"]
    F --> G["Stage 1.4: HomographySolver::warp\nwarpPerspective (INTER_LINEAR)"]
    G --> H["Stage 1.6: IlluminationCorrector\nMorphological Background + Division"]
    H --> I["Stage 1.7: AdaptiveBinarizer\nIntegral-Image Sauvola / Niblack"]
    I --> J["ScanResult { warpedImage, binaryImage, corners, blurScore }"]
```

## Build & Verification

```bash
cmake -S scanner-core -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Static analysis
clang-tidy -p build scanner-core/src/*.cpp
cppcheck --enable=all --std=c++17 --error-exitcode=1 -I scanner-core/include scanner-core/src

# CLI & Benchmark
./build/scanner input.jpg output/
./build/scanner_benchmark scanner-core/assets benchmark_report.json
```
