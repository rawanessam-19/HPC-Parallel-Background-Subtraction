
#include "ImageIO.h"

#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace fs = std::filesystem;

// Load all images from a folder in sorted filename order.
std::vector<cv::Mat> loadImages(const std::string& folderPath)
{
    // Check that the folder exists.
    if (!fs::exists(folderPath) || !fs::is_directory(folderPath))
    {
        throw std::runtime_error("Invalid input folder: " + folderPath);
    }

    std::vector<fs::path> files;

    // Collect supported image files.
    for (const auto& entry : fs::directory_iterator(folderPath))
    {
        if (!entry.is_regular_file())
            continue;

        std::string ext = entry.path().extension().string();

        // Convert extension to lowercase.
        std::transform(
            ext.begin(),
            ext.end(),
            ext.begin(),
            [](unsigned char c) { return std::tolower(c); }
        );

        if (ext == ".jpg" || ext == ".jpeg" ||
            ext == ".png" || ext == ".bmp")
        {
            files.push_back(entry.path());
        }
    }

    // Sort filenames to preserve frame order.
    std::sort(files.begin(), files.end());

    if (files.empty())
    {
        throw std::runtime_error("No images found in input folder.");
    }

    std::vector<cv::Mat> images;

    int expectedWidth = 0;
    int expectedHeight = 0;

    // Read images as grayscale.
    for (const auto& file : files)
    {
        cv::Mat image = cv::imread(
            file.string(),
            cv::IMREAD_GRAYSCALE
        );

        if (image.empty())
        {
            throw std::runtime_error(
                "Failed to read image: " + file.string()
            );
        }

        // Get dimensions from the first image.
        if (images.empty())
        {
            expectedWidth = image.cols;
            expectedHeight = image.rows;
        }
        else
        {
            // Ensure all frames have identical dimensions.
            if (image.cols != expectedWidth ||
                image.rows != expectedHeight)
            {
                throw std::runtime_error(
                    "Image dimensions do not match: " + file.string()
                );
            }
        }

        images.push_back(image);
    }

    return images;
}


// Save a grayscale image from a 1D pixel array.
void saveImage(
    const std::vector<unsigned char>& pixels,
    int width,
    int height,
    const std::string& filePath)
{
    // Validate dimensions and pixel count.
    if (width <= 0 || height <= 0 ||
        pixels.size() != static_cast<size_t>(width) * height)
    {
        throw std::runtime_error("Invalid image dimensions or pixel data.");
    }

    // Create an 8-bit grayscale image.
    cv::Mat image(height, width, CV_8UC1);

    // Copy pixels row by row.
    for (int row = 0; row < height; row++)
    {
        std::copy(
            pixels.begin() + row * width,
            pixels.begin() + (row + 1) * width,
            image.ptr<unsigned char>(row)
        );
    }

    // Save the image.
    if (!cv::imwrite(filePath, image))
    {
        throw std::runtime_error("Failed to save image: " + filePath);
    }
}
