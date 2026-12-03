
#ifndef PREPROCESSING_H
#define PREPROCESSING_H

#include <opencv2/core.hpp>
#include <vector>

// Calculate the mean background using the first M frames.
// Returns a 1D array of floating-point background intensities.
std::vector<float> calculateMeanBackground(
    const std::vector<cv::Mat>& frames,
    int M
);

// Convert the floating-point background into an 8-bit image
// so it can be saved using saveImage().
std::vector<unsigned char> backgroundToPixels(
    const std::vector<float>& background
);

#endif
