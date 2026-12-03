#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include <string>
#include <vector>

// Standard C++ grayscale image representation.
struct GrayImage
{
    int width = 0;
    int height = 0;

    std::vector<unsigned char> pixels;

    // Original input filename, used to preserve frame identity.
    std::string sourceFilename;
};

// Loads grayscale images from a folder.
std::vector<GrayImage> loadImages(
    const std::string& folderPath
);

// Saves a grayscale image.
void saveImage(
    const GrayImage& image,
    const std::string& filePath
);

#endif
