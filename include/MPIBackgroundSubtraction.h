#ifndef MPI_BACKGROUND_SUBTRACTION_H
#define MPI_BACKGROUND_SUBTRACTION_H

#include "ImageIO.h"

#include <mpi.h>

#include <string>
#include <vector>

struct RowPartition
{
    int width = 0;
    int height = 0;

    std::vector<int> pixelCounts;
    std::vector<int> pixelOffsets;

    int firstRow = 0;
    int localRows = 0;
    int localPixels = 0;
};

RowPartition makeRowPartition(int width, int height, MPI_Comm comm);

struct MPIRankTimes
{
    double computationSeconds = 0.0;
    double communicationSeconds = 0.0;
    double savingSeconds = 0.0;
    double totalSeconds = 0.0;
};

std::vector<float> calculateMeanBackgroundMPI(
    const std::vector<GrayImage>& frames,
    int M,
    const RowPartition& partition,
    MPI_Comm comm,
    MPIRankTimes& times
);

std::vector<float> gatherBackgroundMPI(
    const std::vector<float>& localBackground,
    const RowPartition& partition,
    MPI_Comm comm
);

MPIRankTimes runMPIBackgroundSubtraction(
    const std::vector<GrayImage>& frames,
    const std::vector<float>& localBackground,
    int startFrameIndex,
    int totalFrames,
    int threshold,
    const RowPartition& partition,
    const std::string& outputFolder,
    MPI_Comm comm
);

#endif
