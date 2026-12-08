#ifndef MPI_BACKGROUND_SUBTRACTION_H
#define MPI_BACKGROUND_SUBTRACTION_H

// Note: this header must not be called MPI.h. On Windows, file names are
// case-insensitive, so "include/MPI.h" would shadow the real <mpi.h>.

#include "ImageIO.h"

#include <mpi.h>

#include <string>
#include <vector>

// Row-based partition of a width x height image over the processes of a
// communicator. Rows are split as evenly as possible: the first
// (height % processCount) ranks get one extra row, so uneven splits work.
// If there are more processes than rows, the extra ranks get 0 rows.
struct RowPartition
{
    int width = 0;
    int height = 0;

    // Per rank, in pixels. Used directly by MPI_Scatterv / MPI_Gatherv.
    std::vector<int> pixelCounts;
    std::vector<int> pixelOffsets;

    // This rank's share.
    int firstRow = 0;
    int localRows = 0;
    int localPixels = 0;
};

RowPartition makeRowPartition(int width, int height, MPI_Comm comm);

// Times measured by ONE rank (each rank measures its own).
// Reduce them (for example, max over ranks) outside the timed region.
struct MPIRankTimes
{
    double computationSeconds = 0.0;    // local pixel work only
    double communicationSeconds = 0.0;  // time inside Scatterv / Gatherv
    double savingSeconds = 0.0;         // writing masks (root only)
    double totalSeconds = 0.0;          // wall-clock of the whole call
};

// ---------------------------------------------------------------
// All functions below are COLLECTIVE: every rank of comm must call
// them with the same M, frame counts, threshold and partition.
//
// Only the root (rank 0) holds the frames. Other ranks may pass an
// empty vector. If a function throws on the root, the other ranks are
// left waiting inside a collective, so the caller must call MPI_Abort.
// ---------------------------------------------------------------

// Mean background over the first M frames. The root scatters each frame's
// rows, and every rank accumulates its own rows in frame order 0..M-1, so the
// result is bit-identical to calculateMeanBackground().
// Returns this rank's slice of the background (partition.localPixels values).
std::vector<float> calculateMeanBackgroundMPI(
    const std::vector<GrayImage>& frames,
    int M,
    const RowPartition& partition,
    MPI_Comm comm,
    MPIRankTimes& times
);

// Collect the distributed background on the root (for verification or saving).
// Returns the full background on the root and an empty vector elsewhere.
std::vector<float> gatherBackgroundMPI(
    const std::vector<float>& localBackground,
    const RowPartition& partition,
    MPI_Comm comm
);

// Foreground detection for frames [startFrameIndex, totalFrames).
// For each frame: the root scatters the rows, each rank thresholds its rows
// against its local background slice, then the root gathers the mask and
// saves it to outputFolder.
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
