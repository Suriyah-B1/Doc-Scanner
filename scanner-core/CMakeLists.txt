cmake_minimum_required(VERSION 3.16)
project(scanner_core VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SCANNER_ENABLE_TESTS "Build GoogleTest suite" ON)
option(SCANNER_STRICT_WARNINGS "Enable -Wall -Wextra -Werror" ON)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(spdlog QUIET)
find_package(GTest QUIET)

include(FetchContent)
if(NOT spdlog_FOUND)
  FetchContent_Declare(
    spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG v1.14.1
  )
  FetchContent_MakeAvailable(spdlog)
endif()

if(SCANNER_ENABLE_TESTS AND NOT GTest_FOUND)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
  )
  FetchContent_MakeAvailable(googletest)
endif()

add_library(scanner_core STATIC
  src/blur_detector.cpp
  src/page_detector.cpp
  src/homography_solver.cpp
  src/illumination_corrector.cpp
  src/binarizer.cpp
  src/pipeline.cpp
  src/synthetic_generator.cpp
)

target_include_directories(scanner_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(scanner_core
  PUBLIC
    ${OpenCV_LIBS}
    spdlog::spdlog
)

if(SCANNER_STRICT_WARNINGS)
  if(MSVC)
    target_compile_options(scanner_core PRIVATE /W4 /WX)
  else()
    target_compile_options(scanner_core PRIVATE -Wall -Wextra -Wpedantic -Werror)
  endif()
endif()

add_executable(scanner src/cli_main.cpp)
target_link_libraries(scanner PRIVATE scanner_core)

add_executable(scanner_benchmark src/benchmark_main.cpp)
target_link_libraries(scanner_benchmark PRIVATE scanner_core)

if(SCANNER_ENABLE_TESTS)
  enable_testing()
  add_executable(scanner_tests
    tests/test_blur.cpp
    tests/test_page_detection.cpp
    tests/test_homography.cpp
    tests/test_binarization.cpp
    tests/test_pipeline.cpp
  )
  target_link_libraries(scanner_tests PRIVATE scanner_core GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(scanner_tests)
endif()
