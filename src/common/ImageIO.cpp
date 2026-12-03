#include "ImageIO.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;


// Load images using OpenCV and transfer their pixels
// into standard C++ vectors.
std::vector<GrayImage> loadImages(
    const std::string& folderPath
)
{
    if (!fs::exists(folderPath) ||
        !fs::is_directory(folderPath))
    {
        throw std::runtime_error(
            "Invalid input folder: " + folderPath
        );
    }

    std::vector<fs::path> files;

    // Collect supported image files.
    for (const auto& entry : fs::directory_iterator(folderPath))
    {
        if (!entry.is_regular_file())
            continue;

        std::string ext = entry.path().extension().string();

        std::transform(
            ext.begin(),
            ext.end(),
            ext.begin(),
            [](unsigned char c)
            {
                return static_cast<char>(std::tolower(c));
            }
        );

        if (ext == ".jpg" ||
            ext == ".jpeg" ||
            ext == ".png" ||
            ext == ".bmp")
        {
            files.push_back(entry.path());
        }
    }

    // Sort filenames.
    std::sort(files.begin(), files.end());

    if (files.empty())
    {
        throw std::runtime_error(
            "No images found in: " + folderPath
        );
    }

    std::vector<GrayImage> images;

    int expectedWidth = 0;
    int expectedHeight = 0;

    for (const auto& file : files)
    {
        // OpenCV operation: read image.
        cv::Mat mat = cv::imread(
            file.string(),
            cv::IMREAD_GRAYSCALE
        );

        if (mat.empty())
        {
            throw std::runtime_error(
                "Failed to read image: " + file.string()
            );
        }

        if (images.empty())
        {
            expectedWidth = mat.cols;
            expectedHeight = mat.rows;
        }
        else if (mat.cols != expectedWidth ||
                 mat.rows != expectedHeight)
        {
            throw std::runtime_error(
                "Image dimensions do not match: " +
                file.string()
            );
        }

        GrayImage image;

        image.width = mat.cols;
        image.height = mat.rows;
        image.sourceFilename = file.filename().string();

        const size_t pixelCount =
            static_cast<size_t>(image.width) * image.height;

        image.pixels.resize(pixelCount);

        // Copy pixels into standard C++ storage.
        for (int y = 0; y < image.height; ++y)
        {
            const unsigned char* row =
                mat.ptr<unsigned char>(y);

            for (int x = 0; x < image.width; ++x)
            {
                const size_t index =
                    static_cast<size_t>(y) * image.width + x;

                image.pixels[index] = row[x];
            }
        }

        images.push_back(std::move(image));
    }

    return images;
}


// Save an image using OpenCV.
void saveImage(
    const GrayImage& image,
    const std::string& filePath
)
{
    const size_t expectedPixels =
        static_cast<size_t>(image.width) * image.height;

    if (image.width <= 0 ||
        image.height <= 0 ||
        image.pixels.size() != expectedPixels)
    {
        throw std::runtime_error(
            "Invalid image dimensions or pixel data."
        );
    }

    // Create the output directory.
    const fs::path outputPath(filePath);

    if (!outputPath.parent_path().empty())
    {
        fs::create_directories(outputPath.parent_path());
    }

    // OpenCV operation: prepare image for saving.
    cv::Mat mat(
        image.height,
        image.width,
        CV_8UC1
    );

    // Copy standard C++ pixels into the OpenCV image buffer.
    for (int y = 0; y < image.height; ++y)
    {
        unsigned char* row =
            mat.ptr<unsigned char>(y);

        for (int x = 0; x < image.width; ++x)
        {
            const size_t index =
                static_cast<size_t>(y) * image.width + x;

            row[x] = image.pixels[index];
        }
    }

    // OpenCV operation: save image.
    if (!cv::imwrite(filePath, mat))
    {
        throw std::runtime_error(
            "Failed to save image: " + filePath
        );
    }
}