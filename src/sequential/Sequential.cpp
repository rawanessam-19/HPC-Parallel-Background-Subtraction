#include "BackgroundSubtraction.h"
#include "ImageIO.h"

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <stdexcept>

double runSequentialBackgroundSubtraction(
    const std::vector<cv::Mat>& frames,
    const std::vector<float>& background,
    int startFrameIndex,
    int threshold,
    const std::string& outputFolder
) {
    if (frames.empty()) {
        throw std::runtime_error("No frames provided.");
    }

    if (startFrameIndex < 0 ||
        startFrameIndex >= static_cast<int>(frames.size())) {
        throw std::runtime_error("Invalid starting frame index.");
    }

    const int height = frames[0].rows;
    const int width = frames[0].cols;
    const int totalPixels = width * height;

    if (static_cast<int>(background.size()) != totalPixels) {
        throw std::runtime_error("Background dimensions do not match frames.");
    }

    std::filesystem::create_directories(outputFolder);

    auto startTime = std::chrono::high_resolution_clock::now();

    int processedFrames = 0;

    for (int frameIndex = startFrameIndex;
         frameIndex < static_cast<int>(frames.size());
         ++frameIndex) {

        const cv::Mat& frame = frames[frameIndex];

        if (frame.empty() ||
            frame.rows != height ||
            frame.cols != width ||
            frame.channels() != 1) {
            throw std::runtime_error("Invalid frame encountered.");
        }

        std::vector<unsigned char> foreground(totalPixels);

        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {

                int pixelIndex = y * width + x;

                unsigned char currentPixel = frame.at<unsigned char>(y, x);

                float difference = std::abs(
                    static_cast<float>(currentPixel) -
                    background[pixelIndex]
                );

                foreground[pixelIndex] =
                    (difference > threshold) ? 255 : 0;
            }
        }

        // Original frame numbers start from 1.
        int originalFrameNumber = frameIndex + 1;

        std::string filename =
            "frame_" + std::to_string(originalFrameNumber) + ".png";

        std::string outputPath =
            (std::filesystem::path(outputFolder) / filename).string();

        saveImage(foreground, width, height, outputPath);

        ++processedFrames;
    }

    auto endTime = std::chrono::high_resolution_clock::now();

    double executionTime =
        std::chrono::duration<double>(endTime - startTime).count();

    std::cout << "\nSequential detection completed!\n";
    std::cout << "Processed frames: " << processedFrames << '\n';
    std::cout << "Threshold: " << threshold << '\n';
    std::cout << "Execution time: " << executionTime << " seconds\n";
    std::cout << "Output folder: " << outputFolder << '\n';

    return executionTime;
}