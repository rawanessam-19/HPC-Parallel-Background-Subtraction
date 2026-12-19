#ifndef IMAGE_IO_H
#define IMAGE_IO_H

#include <string>
#include <vector>

struct GrayImage
{
    int width = 0;
    int height = 0;

    std::vector<unsigned char> pixels;

    std::string sourceFilename;
};

GrayImage loadImage(
    const std::string& filePath
);

std::vector<GrayImage> loadImages(
    const std::string& folderPath
);

void saveImage(
    const GrayImage& image,
    const std::string& filePath
);

#endif
