#ifndef OPENMP_H
#define OPENMP_H

#include "ImageIO.h"

#include <string>
#include <vector>

std::vector<float> calculateMeanBackgroundOpenMP(
    const std::vector<GrayImage>& frames,
    int M,
    int numThreads
);

double runOpenMPBackgroundSubtraction(
    const std::vector<GrayImage>& frames,
    const std::vector<float>& background,
    int startFrameIndex,
    int threshold,
    int numThreads,
    const std::string& outputFolder
);

#endif
