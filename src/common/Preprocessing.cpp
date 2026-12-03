
#include "Preprocessing.h"

#include <stdexcept>
#include <cstddef>
#include <cmath>

// Calculate the mean background from the first M frames.
std::vector<float> calculateMeanBackground(
    const std::vector<cv::Mat>& frames,
    int M)
{
    // Validate M.
    if (M <= 0 || M > static_cast<int>(frames.size()))
    {
        throw std::runtime_error(
            "Invalid M: it must be between 1 and the number of frames."
        );
    }

    // Validate the first frame.
    if (frames[0].empty() || frames[0].type() != CV_8UC1)
    {
        throw std::runtime_error(
            "Input frames must be non-empty grayscale images."
        );
    }

    const int width = frames[0].cols;
    const int height = frames[0].rows;

    const std::size_t pixelCount =
        static_cast<std::size_t>(width) * height;

    // Accumulate pixel intensities using floating-point values.
    std::vector<float> backgroundSum(pixelCount, 0.0f);

    // Process only the first M frames.
    for (int frameIndex = 0; frameIndex < M; frameIndex++)
    {
        const cv::Mat& frame = frames[frameIndex];

        // Validate each frame.
        if (frame.empty() ||
            frame.type() != CV_8UC1 ||
            frame.cols != width ||
            frame.rows != height)
        {
            throw std::runtime_error(
                "Invalid frame or inconsistent frame dimensions."
            );
        }

        // Access each image row.
        for (int row = 0; row < height; row++)
        {
            const unsigned char* imageRow =
                frame.ptr<unsigned char>(row);

            for (int col = 0; col < width; col++)
            {
                const std::size_t index =
                    static_cast<std::size_t>(row) * width + col;

                backgroundSum[index] += imageRow[col];
            }
        }
    }

    // Calculate the mean intensity at every pixel.
    for (std::size_t i = 0; i < pixelCount; i++)
    {
        backgroundSum[i] /= static_cast<float>(M);
    }

    return backgroundSum;
}


// Convert the floating-point background into 8-bit pixel values.
std::vector<unsigned char> backgroundToPixels(
    const std::vector<float>& background)
{
    std::vector<unsigned char> pixels(background.size());

    for (std::size_t i = 0; i < background.size(); i++)
    {
        float value = std::round(background[i]);

        if (value < 0.0f)
            value = 0.0f;

        if (value > 255.0f)
            value = 255.0f;

        pixels[i] = static_cast<unsigned char>(value);
    }

    return pixels;
}
