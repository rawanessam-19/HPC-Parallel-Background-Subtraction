#include "OpenMP.h"

#include <omp.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

std::vector<float> calculateMeanBackgroundOpenMP(
    const std::vector<GrayImage>& frames,
    int M,
    int numThreads
)
{
    if (frames.empty())
    {
        throw std::runtime_error("No frames available.");
    }

    if (M <= 0 || M > static_cast<int>(frames.size()))
    {
        throw std::runtime_error("Invalid number of background frames.");
    }

    if (numThreads <= 0)
    {
        throw std::runtime_error("Thread count must be greater than zero.");
    }

    const int width = frames[0].width;
    const int height = frames[0].height;
    const size_t pixelCount = static_cast<size_t>(width) * height;

    for (int i = 0; i < M; i++)
    {
        if (frames[i].width != width ||
            frames[i].height != height ||
            frames[i].pixels.size() != pixelCount)
        {
            throw std::runtime_error("Input frames have different dimensions.");
        }
    }

    std::vector<float> background(pixelCount, 0.0f);

    // Each thread calculates different pixel positions.
    // Every pixel is processed independently, so no lock is needed.
    #pragma omp parallel for schedule(static) num_threads(numThreads)
    for (long long p = 0; p < static_cast<long long>(pixelCount); p++)
    {
        float sum = 0.0f;

        for (int frameIndex = 0; frameIndex < M; frameIndex++)
        {
            sum += static_cast<float>(
                frames[frameIndex].pixels[static_cast<size_t>(p)]
            );
        }

        background[static_cast<size_t>(p)] = sum / static_cast<float>(M);
    }

    return background;
}

double runOpenMPBackgroundSubtraction(
    const std::vector<GrayImage>& frames,
    const std::vector<float>& background,
    int startFrameIndex,
    int threshold,
    int numThreads,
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

    if (numThreads <= 0)
    {
        throw std::runtime_error("Thread count must be greater than zero.");
    }

    const int width = frames[0].width;
    const int height = frames[0].height;
    const size_t pixelCount = static_cast<size_t>(width) * height;

    if (background.size() != pixelCount)
    {
        throw std::runtime_error("Background dimensions do not match.");
    }

    for (const GrayImage& frame : frames)
    {
        if (frame.width != width ||
            frame.height != height ||
            frame.pixels.size() != pixelCount)
        {
            throw std::runtime_error("Input frames have different dimensions.");
        }
    }

    fs::create_directories(outputFolder);

    const auto startTime = std::chrono::high_resolution_clock::now();

    for (int frameIndex = startFrameIndex;
         frameIndex < static_cast<int>(frames.size());
         frameIndex++)
    {
        const GrayImage& currentFrame = frames[frameIndex];

        GrayImage mask;
        mask.width = width;
        mask.height = height;
        mask.pixels.resize(pixelCount);

        // Threads process separate pixel positions in the output mask.
        #pragma omp parallel for schedule(static) num_threads(numThreads)
        for (long long p = 0; p < static_cast<long long>(pixelCount); p++)
        {
            const size_t pixelIndex = static_cast<size_t>(p);

            const int difference = std::abs(
                static_cast<int>(currentFrame.pixels[pixelIndex]) -
                static_cast<int>(background[pixelIndex])
            );

            mask.pixels[pixelIndex] =
                (difference > threshold) ? 255 : 0;
        }

        fs::path originalPath(currentFrame.sourceFilename);
        const std::string outputFilename =
            originalPath.stem().string() + "_mask.png";

        const fs::path outputPath =
            fs::path(outputFolder) / outputFilename;

        // Image saving is kept outside the parallel loop.
        saveImage(mask, outputPath.string());
    }

    const auto endTime = std::chrono::high_resolution_clock::now();

    return std::chrono::duration<double>(
        endTime - startTime
    ).count();
}
