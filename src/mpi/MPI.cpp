#include "MPIBackgroundSubtraction.h"

#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace
{
    constexpr int ROOT = 0;

    int rankOf(MPI_Comm comm)
    {
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        return rank;
    }

    // Root-only check that the frames match the partition.
    void validateRootFrames(
        const std::vector<GrayImage>& frames,
        int frameCount,
        const RowPartition& partition)
    {
        if (static_cast<int>(frames.size()) < frameCount)
            throw std::runtime_error("Root does not hold enough frames.");

        const std::size_t pixelCount =
            static_cast<std::size_t>(partition.width) * partition.height;

        for (int f = 0; f < frameCount; ++f)
        {
            const GrayImage& frame = frames[static_cast<std::size_t>(f)];

            if (frame.width != partition.width ||
                frame.height != partition.height ||
                frame.pixels.size() != pixelCount)
            {
                throw std::runtime_error(
                    "Frame dimensions do not match the MPI partition.");
            }
        }
    }
}


// =====================================================
// ROW PARTITION (handles uneven splits)
// Example: 240 rows over 7 processes -> 240 = 7*34 + 2,
// so ranks 0-1 get 35 rows and ranks 2-6 get 34 rows.
// =====================================================
RowPartition makeRowPartition(int width, int height, MPI_Comm comm)
{
    if (width <= 0 || height <= 0)
        throw std::runtime_error("Invalid image dimensions.");

    // MPI counts are int, so the whole image must fit in an int.
    if (static_cast<long long>(width) * height >
        std::numeric_limits<int>::max())
    {
        throw std::runtime_error("Image too large for int MPI counts.");
    }

    int rank = 0;
    int processCount = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processCount);

    RowPartition partition;
    partition.width = width;
    partition.height = height;
    partition.pixelCounts.resize(static_cast<std::size_t>(processCount));
    partition.pixelOffsets.resize(static_cast<std::size_t>(processCount));

    const int baseRows = height / processCount;
    const int extraRows = height % processCount;

    int row = 0;

    for (int r = 0; r < processCount; ++r)
    {
        const int rows = baseRows + (r < extraRows ? 1 : 0);
        const std::size_t ri = static_cast<std::size_t>(r);

        partition.pixelCounts[ri] = rows * width;
        partition.pixelOffsets[ri] = row * width;

        if (r == rank)
        {
            partition.firstRow = row;
            partition.localRows = rows;
            partition.localPixels = rows * width;
        }

        row += rows;
    }

    return partition;
}


// =====================================================
// DISTRIBUTED BACKGROUND ESTIMATION
// Each rank receives only its rows of each of the first M
// frames and accumulates them in frame order 0..M-1, the same
// order as the Sequential version, so the result is bit-identical.
// The background stays distributed: each rank keeps its slice.
// =====================================================
std::vector<float> calculateMeanBackgroundMPI(
    const std::vector<GrayImage>& frames,
    int M,
    const RowPartition& partition,
    MPI_Comm comm,
    MPIRankTimes& times)
{
    const bool isRoot = rankOf(comm) == ROOT;

    if (M <= 0)
        throw std::runtime_error("Invalid background frame count.");

    if (isRoot)
        validateRootFrames(frames, M, partition);

    const int localPixels = partition.localPixels;

    std::vector<float> localBackground(
        static_cast<std::size_t>(localPixels), 0.0f);

    std::vector<unsigned char> chunk(
        static_cast<std::size_t>(localPixels));

    times = MPIRankTimes{};
    const double totalStart = MPI_Wtime();

    for (int f = 0; f < M; ++f)
    {
        const unsigned char* const sendBuffer = isRoot
            ? frames[static_cast<std::size_t>(f)].pixels.data()
            : nullptr;

        const double commStart = MPI_Wtime();

        MPI_Scatterv(
            sendBuffer,
            partition.pixelCounts.data(),
            partition.pixelOffsets.data(),
            MPI_UNSIGNED_CHAR,
            chunk.data(),
            localPixels,
            MPI_UNSIGNED_CHAR,
            ROOT,
            comm);

        const double computeStart = MPI_Wtime();
        times.communicationSeconds += computeStart - commStart;

        for (int i = 0; i < localPixels; ++i)
            localBackground[static_cast<std::size_t>(i)] +=
                static_cast<float>(chunk[static_cast<std::size_t>(i)]);

        times.computationSeconds += MPI_Wtime() - computeStart;
    }

    // Mean.
    const double divideStart = MPI_Wtime();
    const float divisor = static_cast<float>(M);

    for (int i = 0; i < localPixels; ++i)
        localBackground[static_cast<std::size_t>(i)] /= divisor;

    times.computationSeconds += MPI_Wtime() - divideStart;
    times.totalSeconds = MPI_Wtime() - totalStart;

    return localBackground;
}


std::vector<float> gatherBackgroundMPI(
    const std::vector<float>& localBackground,
    const RowPartition& partition,
    MPI_Comm comm)
{
    const bool isRoot = rankOf(comm) == ROOT;

    if (static_cast<int>(localBackground.size()) != partition.localPixels)
        throw std::runtime_error("Local background size does not match partition.");

    std::vector<float> fullBackground;

    if (isRoot)
    {
        fullBackground.resize(
            static_cast<std::size_t>(partition.width) * partition.height);
    }

    MPI_Gatherv(
        localBackground.data(),
        partition.localPixels,
        MPI_FLOAT,
        isRoot ? fullBackground.data() : nullptr,
        partition.pixelCounts.data(),
        partition.pixelOffsets.data(),
        MPI_FLOAT,
        ROOT,
        comm);

    return fullBackground;
}


// =====================================================
// DISTRIBUTED FOREGROUND DETECTION
// Per frame: Scatterv rows -> local |I - B| > TH -> Gatherv mask
// rows to the root -> root saves the full mask.
// Arithmetic is identical to Sequential.cpp, so masks match exactly.
// =====================================================
MPIRankTimes runMPIBackgroundSubtraction(
    const std::vector<GrayImage>& frames,
    const std::vector<float>& localBackground,
    int startFrameIndex,
    int totalFrames,
    int threshold,
    const RowPartition& partition,
    const std::string& outputFolder,
    MPI_Comm comm)
{
    const bool isRoot = rankOf(comm) == ROOT;

    if (startFrameIndex < 0 || startFrameIndex >= totalFrames)
        throw std::runtime_error("Invalid starting frame index.");

    if (static_cast<int>(localBackground.size()) != partition.localPixels)
        throw std::runtime_error("Local background size does not match partition.");

    const std::size_t pixelCount =
        static_cast<std::size_t>(partition.width) * partition.height;

    GrayImage mask;

    if (isRoot)
    {
        validateRootFrames(frames, totalFrames, partition);
        fs::create_directories(outputFolder);

        mask.width = partition.width;
        mask.height = partition.height;
        mask.pixels.resize(pixelCount);
    }

    const int localPixels = partition.localPixels;

    std::vector<unsigned char> localFrame(
        static_cast<std::size_t>(localPixels));

    std::vector<unsigned char> localMask(
        static_cast<std::size_t>(localPixels));

    const float* const bg = localBackground.data();
    const float thresholdF = static_cast<float>(threshold);

    MPIRankTimes times;
    const double totalStart = MPI_Wtime();

    for (int frameIndex = startFrameIndex; frameIndex < totalFrames; ++frameIndex)
    {
        const GrayImage* const currentFrame = isRoot
            ? &frames[static_cast<std::size_t>(frameIndex)]
            : nullptr;

        // 1. Distribute this frame's rows.
        const double scatterStart = MPI_Wtime();

        MPI_Scatterv(
            isRoot ? currentFrame->pixels.data() : nullptr,
            partition.pixelCounts.data(),
            partition.pixelOffsets.data(),
            MPI_UNSIGNED_CHAR,
            localFrame.data(),
            localPixels,
            MPI_UNSIGNED_CHAR,
            ROOT,
            comm);

        const double computeStart = MPI_Wtime();
        times.communicationSeconds += computeStart - scatterStart;

        // 2. Local difference + threshold.
        for (int i = 0; i < localPixels; ++i)
        {
            const std::size_t pi = static_cast<std::size_t>(i);

            const float difference = std::fabs(
                static_cast<float>(localFrame[pi]) - bg[pi]);

            localMask[pi] = (difference > thresholdF) ? 255 : 0;
        }

        const double gatherStart = MPI_Wtime();
        times.computationSeconds += gatherStart - computeStart;

        // 3. Rebuild the complete mask on the root.
        MPI_Gatherv(
            localMask.data(),
            localPixels,
            MPI_UNSIGNED_CHAR,
            isRoot ? mask.pixels.data() : nullptr,
            partition.pixelCounts.data(),
            partition.pixelOffsets.data(),
            MPI_UNSIGNED_CHAR,
            ROOT,
            comm);

        const double gatherEnd = MPI_Wtime();
        times.communicationSeconds += gatherEnd - gatherStart;

        // 4. Root saves the mask.
        if (isRoot)
        {
            const std::string outputFilename =
                fs::path(currentFrame->sourceFilename).stem().string() +
                "_mask.png";

            saveImage(mask, (fs::path(outputFolder) / outputFilename).string());

            times.savingSeconds += MPI_Wtime() - gatherEnd;
        }
    }

    times.totalSeconds = MPI_Wtime() - totalStart;

    return times;
}
