#ifndef BACKGROUND_SUBTRACTION_H
#define BACKGROUND_SUBTRACTION_H

#include "ImageIO.h"

#include <string>
#include <vector>

struct ExecutionTimes
{
    double computationSeconds = 0.0;
    double savingSeconds = 0.0;
    double totalSeconds = 0.0;
};

ExecutionTimes runSequentialBackgroundSubtraction(
    const std::vector<GrayImage>& frames,
    const std::vector<float>& background,
    int startFrameIndex,
    int threshold,
    const std::string& outputFolder
);

#endif
