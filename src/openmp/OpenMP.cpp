#include "ImageIO.h"
#include "BackgroundSubtraction.h"
#include "OpenMP.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace
{
    // Frames processed per parallel region. Larger batches mean fewer
    // fork/join barriers; 64 masks of 720x576 is only ~26 MB.
    constexpr int FRAME_BATCH_SIZE = 64;

    // Rows per background-estimation work unit. 8 rows of a
    // 720-pixel frame = 23 KB of float accumulators (fits L1/L2).
    constexpr int ROWS_PER_BLOCK = 8;

    // Check that all frames share one valid size.
    void validateFrames(
        const std::vector<GrayImage>& frames,
        int& width,
        int& height,
        std::size_t& pixelCount)
    {
        if (frames.empty())
            throw std::runtime_error("No frames available.");

        width = frames[0].width;
        height = frames[0].height;

        if (width <= 0 || height <= 0)
            throw std::runtime_error("Invalid image dimensions.");

        pixelCount =
            static_cast<std::size_t>(width) *
            static_cast<std::size_t>(height);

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
    }
}


// =====================================================
// PARALLEL BACKGROUND ESTIMATION
// Work unit = a block of image rows. Each thread owns whole
// blocks, so no two threads ever write the same background pixel
// (no races, no atomics, no reduction needed).
// Inside a block we stream frame by frame, so the block's
// accumulator stays in cache and frame reads stay sequential.
// Frames are added in the same order (0..M-1) as the sequential
// version, so every float sum is bit-identical.
// =====================================================
std::vector<float> calculateMeanBackgroundOpenMP(
    const std::vector<GrayImage>& frames,
    int M,
    int numThreads)
{
    if (numThreads <= 0)
        throw std::runtime_error("Thread count must be greater than zero.");

    int width = 0;
    int height = 0;
    std::size_t pixelCount = 0;

    validateFrames(frames, width, height, pixelCount);

    if (M <= 0 || M > static_cast<int>(frames.size()))
        throw std::runtime_error("Invalid background frame count.");

    std::vector<float> background(pixelCount, 0.0f);
    float* const bg = background.data();
    const float divisor = static_cast<float>(M);

    const int blockCount =
        (height + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    // Signed int loop index: required by MSVC /openmp (OpenMP 2.0).
    #pragma omp parallel for schedule(static) num_threads(numThreads)
    for (int block = 0; block < blockCount; ++block)
    {
        const int firstRow = block * ROWS_PER_BLOCK;
        const int lastRow = std::min(firstRow + ROWS_PER_BLOCK, height);

        const std::size_t begin =
            static_cast<std::size_t>(firstRow) * width;
        const int length = (lastRow - firstRow) * width;

        float* const acc = bg + begin;

        // Sum this block over the first M frames.
        for (int f = 0; f < M; ++f)
        {
            const unsigned char* const src =
                frames[static_cast<std::size_t>(f)].pixels.data() + begin;

            for (int i = 0; i < length; ++i)
                acc[i] += static_cast<float>(src[i]);
        }

        // Mean.
        for (int i = 0; i < length; ++i)
            acc[i] /= divisor;
    }

    return background;
}


// =====================================================
// PARALLEL FOREGROUND DETECTION
// Work unit = one (frame, row) pair inside a batch.
// The index is decoded once per ROW (not per pixel), and the
// inner pixel loop is contiguous, so the compiler can vectorize it.
// Arithmetic is identical to Sequential.cpp, so masks match exactly.
// =====================================================
ExecutionTimes runOpenMPPixelBackgroundSubtraction(
    const std::vector<GrayImage>& frames,
    const std::vector<float>& background,
    int startFrameIndex,
    int threshold,
    int numThreads,
    const std::string& outputFolder)
{
    if (numThreads <= 0)
        throw std::runtime_error("Thread count must be greater than zero.");

    int width = 0;
    int height = 0;
    std::size_t pixelCount = 0;

    validateFrames(frames, width, height, pixelCount);

    if (startFrameIndex < 0 ||
        startFrameIndex >= static_cast<int>(frames.size()))
        throw std::runtime_error("Invalid starting frame index.");

    if (background.size() != pixelCount)
        throw std::runtime_error("Background dimensions do not match.");

    fs::create_directories(outputFolder);

    ExecutionTimes times;

    const float* const bg = background.data();
    const float thresholdF = static_cast<float>(threshold);

    const int detectionFrameCount =
        static_cast<int>(frames.size()) - startFrameIndex;

    const auto totalStart = Clock::now();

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

        // Raw pointers so the parallel loop does no vector indexing.
        std::vector<const unsigned char*> srcPtrs(
            static_cast<std::size_t>(batchCount));

        std::vector<unsigned char*> dstPtrs(
            static_cast<std::size_t>(batchCount));

        // Prepare output buffers and filenames (outside the timed region).
        for (int local = 0; local < batchCount; ++local)
        {
            const std::size_t li = static_cast<std::size_t>(local);

            const GrayImage& currentFrame =
                frames[static_cast<std::size_t>(
                    startFrameIndex + batchStart + local)];

            GrayImage& mask = masks[li];
            mask.width = width;
            mask.height = height;
            mask.pixels.resize(pixelCount);

            srcPtrs[li] = currentFrame.pixels.data();
            dstPtrs[li] = mask.pixels.data();

            outputPaths[li] =
                (fs::path(outputFolder) /
                 (fs::path(currentFrame.sourceFilename).stem().string() +
                  "_mask.png")).string();
        }

        const int rowsInBatch = batchCount * height;

        const auto computationStart = Clock::now();

        #pragma omp parallel for schedule(static) num_threads(numThreads)
        for (int item = 0; item < rowsInBatch; ++item)
        {
            const int local = item / height;
            const int y = item - local * height;

            const std::size_t rowOffset =
                static_cast<std::size_t>(y) * width;

            const unsigned char* const src =
                srcPtrs[static_cast<std::size_t>(local)] + rowOffset;

            unsigned char* const dst =
                dstPtrs[static_cast<std::size_t>(local)] + rowOffset;

            const float* const bgRow = bg + rowOffset;

            for (int x = 0; x < width; ++x)
            {
                const float difference = std::fabs(
                    static_cast<float>(src[x]) - bgRow[x]);

                dst[x] = (difference > thresholdF) ? 255 : 0;
            }
        }

        const auto computationEnd = Clock::now();

        times.computationSeconds +=
            std::chrono::duration<double>(
                computationEnd - computationStart).count();

        // ---------------------------------------------
        // Parallel mask saving (one file per thread task).
        // ---------------------------------------------
        std::vector<std::exception_ptr> saveErrors(
            static_cast<std::size_t>(batchCount));

        const auto savingStart = Clock::now();

        #pragma omp parallel for schedule(dynamic, 1) num_threads(numThreads)
        for (int local = 0; local < batchCount; ++local)
        {
            try
            {
                saveImage(
                    masks[static_cast<std::size_t>(local)],
                    outputPaths[static_cast<std::size_t>(local)]);
            }
            catch (...)
            {
                saveErrors[static_cast<std::size_t>(local)] =
                    std::current_exception();
            }
        }

        const auto savingEnd = Clock::now();

        times.savingSeconds +=
            std::chrono::duration<double>(
                savingEnd - savingStart).count();

        // Exceptions cannot leave an OpenMP region; rethrow here.
        for (const std::exception_ptr& error : saveErrors)
        {
            if (error)
                std::rethrow_exception(error);
        }
    }

    const auto totalEnd = Clock::now();

    times.totalSeconds =
        std::chrono::duration<double>(totalEnd - totalStart).count();

    return times;
}
