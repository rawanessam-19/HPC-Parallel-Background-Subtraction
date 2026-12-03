#include "ImageIO.h"
#include "Preprocessing.h"
#include "BackgroundSubtraction.h"

#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <stdexcept>

int main() {
    try {
        // Configuration
        const std::string inputFolder =
            "datasets/baseline/highway/input";

        const std::string backgroundOutput =
            "output/preprocessing";

        const std::string detectionOutput =
            "output/sequential/highway";

        const int threshold = 30;

        // Load input frames
        std::cout << "Loading Highway frames...\n";

        std::vector<cv::Mat> frames = loadImages(inputFolder);

        if (frames.empty()) {
            throw std::runtime_error("No images found.");
        }

        const int totalFrames = static_cast<int>(frames.size());

        const int width = frames[0].cols;
        const int height = frames[0].rows;

        // Use first 20% for background initialization
        const int M = static_cast<int>(totalFrames * 0.20);

        std::cout << "Number of frames: " << totalFrames << '\n';
        std::cout << "Image dimensions: "
                  << width << " x " << height << '\n';

        std::cout << "Background frames: " << M << '\n';
        std::cout << "Detection frames: " << totalFrames - M << '\n';

        // Calculate mean background
        std::cout << "\nCalculating mean background...\n";

        std::vector<float> background =
            calculateMeanBackground(frames, M);

        std::cout << "Mean background calculated successfully!\n";

        // Save mean background image
        std::filesystem::create_directories(backgroundOutput);

        std::vector<unsigned char> backgroundPixels =
            backgroundToPixels(background);

        std::string backgroundPath =
            backgroundOutput + "/highway_mean_background.png";

        saveImage(
            backgroundPixels,
            width,
            height,
            backgroundPath
        );

        std::cout << "Background saved: "
                  << backgroundPath << '\n';

        // Sequential foreground detection
        std::cout << "\nStarting Sequential Background Subtraction...\n";

        double executionTime = runSequentialBackgroundSubtraction(
            frames,
            background,
            M,
            threshold,
            detectionOutput
        );

        std::cout << "\n========== RESULTS ==========\n";
        std::cout << "Total frames: " << totalFrames << '\n';
        std::cout << "Background frames: " << M << '\n';
        std::cout << "Detection frames: " << totalFrames - M << '\n';
        std::cout << "Threshold: " << threshold << '\n';
        std::cout << "Sequential execution time: "
                  << executionTime << " seconds\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "\nERROR: " << e.what() << '\n';
        return 1;
    }
}