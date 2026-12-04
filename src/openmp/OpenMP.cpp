
#include "../../include/ImageIO.h"
#include "../../include/BackgroundSubtraction.h"
#include "../../include/OpenMP.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace
{
    constexpr int FRAME_BATCH_SIZE = 16;
}

ExecutionTimes runOpenMPPixelBackgroundSubtraction(
    const std::vector<GrayImage>& frames,
    const std::vector<float>& background,
    int startFrameIndex,
    int threshold,
    int numThreads,
    const std::string& outputFolder)
{
    // Validate input.
    if (frames.empty())
        throw std::runtime_error("No frames available.");

    if (startFrameIndex < 0 ||
        startFrameIndex >= static_cast<int>(frames.size()))
        throw std::runtime_error("Invalid starting frame index.");

    if (numThreads <= 0)
        throw std::runtime_error("Thread count must be greater than zero.");

    const int width = frames[0].width;
    const int height = frames[0].height;

    if (width <= 0 || height <= 0)
        throw std::runtime_error("Invalid image dimensions.");

    const std::size_t pixelCount =
        static_cast<std::size_t>(width) *
        static_cast<std::size_t>(height);

    if (background.size() != pixelCount)
        throw std::runtime_error("Background dimensions do not match.");

    for (const GrayImage& frame : frames)
    {
        if (frame.width != width ||
            frame.height != height ||
            frame.pixels.size() != pixelCount)
        {
            throw std::runtime_error(
                "Input frames have different dimensions.");
        }
    }

    fs::create_directories(outputFolder);

    ExecutionTimes times;

    const auto totalStart = Clock::now();

    const int detectionFrameCount =
        static_cast<int>(frames.size()) - startFrameIndex;

    // Process frames in batches to limit memory usage.
    for (int batchStart = 0;
         batchStart < detectionFrameCount;
         batchStart += FRAME_BATCH_SIZE)
    {
        const int batchCount = std::min(
            FRAME_BATCH_SIZE,
            detectionFrameCount - batchStart);

        std::vector<GrayImage> masks(
            static_cast<std::size_t>(batchCount));

        std::vector<std::string> outputPaths(
            static_cast<std::size_t>(batchCount));

        // Prepare output masks and filenames.
        for (int localIndex = 0;
             localIndex < batchCount;
             ++localIndex)
        {
            const int frameIndex =
                startFrameIndex + batchStart + localIndex;

            const GrayImage& currentFrame =
                frames[static_cast<std::size_t>(frameIndex)];

            GrayImage& mask =
                masks[static_cast<std::size_t>(localIndex)];

            mask.width = width;
            mask.height = height;
            mask.pixels.resize(pixelCount);

            const fs::path originalPath(
                currentFrame.sourceFilename);

            const std::string outputFilename =
                originalPath.stem().string() + "_mask.png";

            outputPaths[static_cast<std::size_t>(localIndex)] =
                (fs::path(outputFolder) / outputFilename).string();
        }

        // ==========================================
        // PIXEL-LEVEL OPENMP PARALLELISM
        // Process all pixels across the batch
        // in one parallel loop.
        // ==========================================

        if (pixelCount >
            static_cast<std::size_t>(
                std::numeric_limits<long long>::max() / batchCount))
        {
            throw std::runtime_error("Batch workload is too large.");
        }

        const long long totalWork =
            static_cast<long long>(batchCount) *
            static_cast<long long>(pixelCount);

        const auto computationStart = Clock::now();

        #pragma omp parallel for schedule(static) num_threads(numThreads)
        for (long long p = 0; p < totalWork; ++p)
        {
            // Map the flattened index to its frame and pixel.
            const int localIndex =
                static_cast<int>(
                    p / static_cast<long long>(pixelCount));

            const std::size_t pixelIndex =
                static_cast<std::size_t>(
                    p % static_cast<long long>(pixelCount));

            const int frameIndex =
                startFrameIndex + batchStart + localIndex;

            const GrayImage& currentFrame =
                frames[static_cast<std::size_t>(frameIndex)];

            GrayImage& mask =
                masks[static_cast<std::size_t>(localIndex)];

            // Original background subtraction algorithm.
            const int difference = std::abs(
                static_cast<int>(currentFrame.pixels[pixelIndex]) -
                static_cast<int>(background[pixelIndex]));

            mask.pixels[pixelIndex] =
                (difference > threshold) ? 255 : 0;
        }

        const auto computationEnd = Clock::now();

        times.computationSeconds +=
            std::chrono::duration<double>(
                computationEnd - computationStart).count();

        // ==========================================
        // PARALLEL MASK SAVING
        // ==========================================

        std::vector<std::exception_ptr> saveErrors(
            static_cast<std::size_t>(batchCount));

        const auto savingStart = Clock::now();

        #pragma omp parallel for schedule(static) num_threads(numThreads)
        for (int localIndex = 0;
             localIndex < batchCount;
             ++localIndex)
        {
            try
            {
                saveImage(
                    masks[static_cast<std::size_t>(localIndex)],
                    outputPaths[static_cast<std::size_t>(localIndex)]);
            }
            catch (...)
            {
                saveErrors[static_cast<std::size_t>(localIndex)] =
                    std::current_exception();
            }
        }

        const auto savingEnd = Clock::now();

        times.savingSeconds +=
            std::chrono::duration<double>(
                savingEnd - savingStart).count();

        // Propagate saving errors outside the OpenMP region.
        for (const std::exception_ptr& error : saveErrors)
        {
            if (error)
                std::rethrow_exception(error);
        }
    }

    const auto totalEnd = Clock::now();

    times.totalSeconds =
        std::chrono::duration<double>(
            totalEnd - totalStart).count();

    return times;
}
