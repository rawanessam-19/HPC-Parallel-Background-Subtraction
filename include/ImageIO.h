#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include <opencv2/core.hpp>
#include <string>
#include <vector>

// Loads supported image files from a folder in sorted filename order.
// Images are returned in grayscale.
std::vector<cv::Mat> loadImages(const std::string& folderPath);

// Saves a grayscale image stored as a one-dimensional pixel array.
void saveImage(
    const std::vector<unsigned char>& pixels,
    int width,
    int height,
    const std::string& filePath
);

#endif
