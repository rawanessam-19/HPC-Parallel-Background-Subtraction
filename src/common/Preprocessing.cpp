#include "Preprocessing.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

std::vector<float> calculateMeanBackground(
    const std::vector<GrayImage>& frames,
    int M
)
{
    if (frames.empty())
    {
        throw std::runtime_error("No frames available.");
    }

    if (M <= 0 || M > static_cast<int>(frames.size()))
    {
        throw std::runtime_error("Invalid background frame count.");
    }

    const int width = frames[0].width;
    const int height = frames[0].height;

    const size_t pixelCount =
        static_cast<size_t>(width) * height;

    std::vector<float> background(pixelCount, 0.0f);

    // Accumulate pixels from the first M frames.
    for (int frameIndex = 0; frameIndex < M; frameIndex++)
    {
        const GrayImage& frame = frames[frameIndex];

        if (frame.width != width || frame.height != height)
        {
            throw std::runtime_error(
                "Frame dimensions do not match."
            );
        }

        for (size_t pixelIndex = 0;
             pixelIndex < pixelCount;
             pixelIndex++)
        {
            background[pixelIndex] +=
                static_cast<float>(frame.pixels[pixelIndex]);
        }
    }

    // Calculate the mean background.
    for (size_t pixelIndex = 0;
         pixelIndex < pixelCount;
         pixelIndex++)
    {
        background[pixelIndex] /= static_cast<float>(M);
    }

    return background;
}

GrayImage backgroundToImage(
    const std::vector<float>& background,
    int width,
    int height
)
{
    GrayImage image;

    image.width = width;
    image.height = height;

    const size_t pixelCount =
        static_cast<size_t>(width) * height;

    if (background.size() != pixelCount)
    {
        throw std::runtime_error(
            "Background dimensions do not match."
        );
    }

    image.pixels.resize(pixelCount);

    for (size_t i = 0; i < pixelCount; i++)
    {
        float value = std::round(background[i]);

        value = std::clamp(value, 0.0f, 255.0f);

        image.pixels[i] =
            static_cast<unsigned char>(value);
    }

    return image;
}