#include "BackgroundSubtraction.h"

#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>
#include <cstdlib>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

ExecutionTimes runSequentialBackgroundSubtraction(
    const std::vector<GrayImage>& frames,
    const std::vector<float>& background,
    int startFrameIndex,
    int threshold,
    const std::string& outputFolder)
{
    if (frames.empty())
        throw std::runtime_error("No frames available.");

    if (startFrameIndex < 0 || startFrameIndex >= static_cast<int>(frames.size()))
        throw std::runtime_error("Invalid starting frame index.");

    const int width = frames[0].width;
    const int height = frames[0].height;
    const size_t pixelCount = static_cast<size_t>(width) * height;

    if (background.size() != pixelCount)
        throw std::runtime_error("Background dimensions do not match.");

    fs::create_directories(outputFolder);
    ExecutionTimes times;
    const auto totalStart = Clock::now();

    for (int frameIndex = startFrameIndex;
         frameIndex < static_cast<int>(frames.size()); ++frameIndex)
    {
        const GrayImage& currentFrame = frames[frameIndex];
        GrayImage mask;
        mask.width = width;
        mask.height = height;
        mask.pixels.resize(pixelCount);

        const auto computationStart = Clock::now();

        for (size_t pixelIndex = 0; pixelIndex < pixelCount; ++pixelIndex)
        {
            // B(p) stays a float, so |I - B| > TH uses the exact mean.
            const float difference = std::fabs(
                static_cast<float>(currentFrame.pixels[pixelIndex]) -
                background[pixelIndex]);

            mask.pixels[pixelIndex] =
                (difference > static_cast<float>(threshold)) ? 255 : 0;
        }

        const auto computationEnd = Clock::now();
        times.computationSeconds +=
            std::chrono::duration<double>(computationEnd - computationStart).count();

        const fs::path originalPath(currentFrame.sourceFilename);
        const std::string outputFilename = originalPath.stem().string() + "_mask.png";
        const fs::path outputPath = fs::path(outputFolder) / outputFilename;

        const auto savingStart = Clock::now();
        saveImage(mask, outputPath.string());
        const auto savingEnd = Clock::now();
        times.savingSeconds +=
            std::chrono::duration<double>(savingEnd - savingStart).count();
    }

    const auto totalEnd = Clock::now();
    times.totalSeconds =
        std::chrono::duration<double>(totalEnd - totalStart).count();

    return times;
}