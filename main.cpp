
#include "ImageIO.h"
#include "Preprocessing.h"
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

int main(int argc, char* argv[])
{
    try
    {
        // Default input and output paths.
        std::string inputFolder =
            "datasets/baseline/highway/input";

        std::string outputFolder =
            "output/preprocessing";

        // Allow the input folder to be provided through command-line arguments.
        if (argc >= 2)
        {
            inputFolder = argv[1];
        }

        // Allow the output folder to be provided through command-line arguments.
        if (argc >= 3)
        {
            outputFolder = argv[2];
        }

        // Number of frames used to calculate the background.
        const int M = 340;

        std::cout << "====================================" << std::endl;
        std::cout << "  Background Subtraction - Test" << std::endl;
        std::cout << "====================================" << std::endl;

        // STEP 1: Load dataset frames.
        std::cout << "\nLoading images..." << std::endl;

        std::vector<cv::Mat> images = loadImages(inputFolder);

        std::cout << "Images loaded successfully!" << std::endl;
        std::cout << "Number of frames: " << images.size() << std::endl;
        std::cout << "Image width: " << images[0].cols << std::endl;
        std::cout << "Image height: " << images[0].rows << std::endl;

        // STEP 2: Validate the number of frames.
        if (static_cast<int>(images.size()) < M)
        {
            throw std::runtime_error(
                "Not enough frames to calculate the background."
            );
        }

        // STEP 3: Calculate the mean background.
        std::cout << "\nCalculating mean background..." << std::endl;

        std::vector<float> background =
            calculateMeanBackground(images, M);

        std::cout << "Mean background calculated successfully!" << std::endl;

        // STEP 4: Convert the background to 8-bit pixels.
        std::vector<unsigned char> backgroundPixels =
            backgroundToPixels(background);

        // STEP 5: Create output directory.
        fs::create_directories(outputFolder);

        // STEP 6: Save the mean background image.
        std::string outputPath =
            outputFolder + "/highway_mean_background.png";

        saveImage(
            backgroundPixels,
            images[0].cols,
            images[0].rows,
            outputPath
        );

        std::cout << "\nBackground image saved successfully!" << std::endl;
        std::cout << "Output: " << outputPath << std::endl;
        std::cout << "Frames used: " << M << std::endl;

        std::cout << "\nProcessing completed successfully!" << std::endl;
    }
    catch (const std::exception& error)
    {
        std::cerr << "\nERROR: " << error.what() << std::endl;
        return 1;
    }

    return 0;
}
