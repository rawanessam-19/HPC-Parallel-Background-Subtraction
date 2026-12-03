#ifndef BACKGROUND_SUBTRACTION_H
#define BACKGROUND_SUBTRACTION_H

#include <opencv2/core.hpp>
#include <vector>
#include <string>

double runSequentialBackgroundSubtraction(
    const std::vector<cv::Mat>& frames,
    const std::vector<float>& background,
    int startFrameIndex,
    int threshold,
    const std::string& outputFolder
);

#endif