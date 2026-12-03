#include "BackgroundSubtraction.h"

#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

double runSequentialBackgroundSubtraction(
    const std::vector<GrayImage>& frames,
    const std::vector<float>& background,
    int startFrameIndex,
    int threshold,
    const std::string& outputFolder
)
{
    if (frames.empty())
    {
        throw std::runtime_error("No frames available.");
    }

    if (startFrameIndex < 0 ||
        startFrameIndex >= static_cast<int>(frames.size()))
    {
        throw std::runtime_error("Invalid starting frame index.");
    }

    const int width = frames[0].width;
    const int height = frames[0].height;

    const size_t pixelCount =
        static_cast<size_t>(width) * height;

    if (background.size() != pixelCount)
    {
        throw std::runtime_error(
            "Background dimensions do not match."
        );
    }

    fs::create_directories(outputFolder);

    const auto startTime = std::chrono::high_resolution_clock::now();

    // Process all frames after the background frames.
    for (int frameIndex = startFrameIndex;
         frameIndex < static_cast<int>(frames.size());
         frameIndex++)
    {
        const GrayImage& currentFrame = frames[frameIndex];

        GrayImage mask;

        mask.width = width;
        mask.height = height;
        mask.pixels.resize(pixelCount);

        // Pixel-wise background subtraction.
        for (size_t pixelIndex = 0;
             pixelIndex < pixelCount;
             pixelIndex++)
        {
            int difference = std::abs(
                static_cast<int>(currentFrame.pixels[pixelIndex]) -
                static_cast<int>(background[pixelIndex])
            );

            // Binary thresholding.
            if (difference > threshold)
            {
                mask.pixels[pixelIndex] = 255;
            }
            else
            {
                mask.pixels[pixelIndex] = 0;
            }
        }

        // Preserve the original frame filename.
        fs::path originalPath(currentFrame.sourceFilename);

        std::string outputFilename =
            originalPath.stem().string() + "_mask.png";

        fs::path outputPath =
            fs::path(outputFolder) / outputFilename;

        saveImage(mask, outputPath.string());
    }

    const auto endTime = std::chrono::high_resolution_clock::now();

    return std::chrono::duration<double>(
        endTime - startTime
    ).count();
}