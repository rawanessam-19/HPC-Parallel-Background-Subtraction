#ifndef OPENMP_H
#define OPENMP_H

#include "ImageIO.h"
#include "BackgroundSubtraction.h"

#include <string>
#include <vector>

// Parallel mean background over the first M frames.
// Produces a result bit-identical to calculateMeanBackground().
std::vector<float> calculateMeanBackgroundOpenMP(
    const std::vector<GrayImage>& frames,
    int M,
    int numThreads
);

// Parallel foreground detection + thresholding + mask saving.
ExecutionTimes runOpenMPPixelBackgroundSubtraction(
    const std::vector<GrayImage>& frames,
    const std::vector<float>& background,
    int startFrameIndex,
    int threshold,
    int numThreads,
    const std::string& outputFolder
);

#endif
