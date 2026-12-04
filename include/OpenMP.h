#ifndef OPENMP_H
#define OPENMP_H

#include "ImageIO.h"
#include "BackgroundSubtraction.h"

#include <string>
#include <vector>

ExecutionTimes runOpenMPPixelBackgroundSubtraction(
    const std::vector<GrayImage>& frames,
    const std::vector<float>& background,
    int startFrameIndex,
    int threshold,
    int numThreads,
    const std::string& outputFolder
);

#endif