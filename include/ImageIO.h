
#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include <string>
#include <vector>

// Grayscale image representation.
struct GrayImage
{
    int width = 0;
    int height = 0;

    std::vector<unsigned char> pixels;

    // Original input image filename.
    std::string sourceFilename;
};

// Load one image as grayscale.
GrayImage loadImage(
    const std::string& filePath
);

// Load grayscale images from a folder.
std::vector<GrayImage> loadImages(
    const std::string& folderPath
);

// Save a grayscale image.
void saveImage(
    const GrayImage& image,
    const std::string& filePath
);

#endif
