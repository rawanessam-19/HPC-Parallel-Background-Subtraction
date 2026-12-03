#include "ImageIO.h"
#include "Preprocessing.h"
#include "BackgroundSubtraction.h"

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

const std::vector<std::string> SEQUENCES =
{
    "highway",
    "office",
    "pedestrians",
    "PETS2006"
};

const double BACKGROUND_RATIO = 0.20;
const int DEFAULT_THRESHOLD = 30;

std::vector<fs::path> getMaskFiles(
    const std::string& folder
)
{
    std::vector<fs::path> files;

    if (!fs::exists(folder))
    {
        return files;
    }

    for (const auto& entry : fs::directory_iterator(folder))
    {
        if (!entry.is_regular_file())
        {
            continue;
        }

        const std::string extension =
            entry.path().extension().string();

        const std::string stem =
            entry.path().stem().string();

        if (extension == ".png" &&
            stem.size() >= 5 &&
            stem.compare(stem.size() - 5, 5, "_mask") == 0)
        {
            files.push_back(entry.path());
        }
    }

    std::sort(files.begin(), files.end());

    return files;
}

void saveInspectionSamples(
    const std::string& sequence,
    const std::vector<fs::path>& masks,
    const std::string& inspectionRoot
)
{
    if (masks.empty())
    {
        return;
    }

    const size_t beginningIndex = 0;
    const size_t middleIndex = masks.size() / 2;
    const size_t endIndex = masks.size() - 1;

    const std::string sequenceFolder =
        (fs::path(inspectionRoot) / sequence).string();

    fs::create_directories(sequenceFolder);

    fs::copy_file(
        masks[beginningIndex],
        fs::path(sequenceFolder) / "beginning.png",
        fs::copy_options::overwrite_existing
    );

    fs::copy_file(
        masks[middleIndex],
        fs::path(sequenceFolder) / "middle.png",
        fs::copy_options::overwrite_existing
    );

    fs::copy_file(
        masks[endIndex],
        fs::path(sequenceFolder) / "end.png",
        fs::copy_options::overwrite_existing
    );
}

int main(int argc, char* argv[])
{
    try
    {
        int threshold = DEFAULT_THRESHOLD;
        double backgroundRatio = BACKGROUND_RATIO;

        if (argc >= 2)
        {
            threshold = std::stoi(argv[1]);
        }

        if (argc >= 3)
        {
            backgroundRatio = std::stod(argv[2]);
        }

        if (threshold < 0 || threshold > 255)
        {
            throw std::runtime_error(
                "Threshold must be between 0 and 255."
            );
        }

        if (backgroundRatio <= 0.0 ||
            backgroundRatio >= 1.0)
        {
            throw std::runtime_error(
                "Background ratio must be between 0 and 1."
            );
        }

        const std::string datasetRoot =
            "datasets/baseline";

        const std::string outputRoot =
            "output";

        const std::string preprocessingRoot =
            outputRoot + "/preprocessing";

        const std::string sequentialRoot =
            outputRoot + "/sequential";

        const std::string inspectionRoot =
            outputRoot + "/inspection";

        std::cout << "=====================================\n";
        std::cout << " Sequential Background Subtraction\n";
        std::cout << "=====================================\n";

        std::cout << "Threshold: " << threshold << '\n';
        std::cout << "Background ratio: "
                  << backgroundRatio * 100.0 << "%\n\n";

        bool allSuccessful = true;

        for (const std::string& sequence : SEQUENCES)
        {
            std::cout << "-------------------------------------\n";
            std::cout << "Sequence: " << sequence << '\n';
            std::cout << "-------------------------------------\n";

            try
            {
                const std::string inputFolder =
                    datasetRoot + "/" + sequence + "/input";

                const std::string outputFolder =
                    sequentialRoot + "/" + sequence;

                const std::string backgroundFolder =
                    preprocessingRoot + "/" + sequence;

                // Load input frames.
                std::cout << "Loading images...\n";

                std::vector<GrayImage> frames =
                    loadImages(inputFolder);

                const int totalFrames =
                    static_cast<int>(frames.size());

                // Calculate the number of background frames.
                int M = static_cast<int>(
                    totalFrames * backgroundRatio
                );

                if (M <= 0 || M >= totalFrames)
                {
                    throw std::runtime_error(
                        "Invalid number of background frames."
                    );
                }

                const int detectionFrames =
                    totalFrames - M;

                std::cout << "Total frames: "
                          << totalFrames << '\n';

                std::cout << "Background frames (M): "
                          << M << '\n';

                std::cout << "Detection frames: "
                          << detectionFrames << '\n';

                std::cout << "Image dimensions: "
                          << frames[0].width << " x "
                          << frames[0].height << '\n';

                // Calculate mean background using first M frames.
                std::cout << "Calculating mean background...\n";

                std::vector<float> background =
                    calculateMeanBackground(frames, M);

                // Save background image for inspection.
                GrayImage backgroundImage =
                    backgroundToImage(
                        background,
                        frames[0].width,
                        frames[0].height
                    );

                fs::create_directories(backgroundFolder);

                saveImage(
                    backgroundImage,
                    backgroundFolder + "/mean_background.png"
                );

                // Clear previous sequential outputs.
                if (fs::exists(outputFolder))
                {
                    fs::remove_all(outputFolder);
                }

                fs::create_directories(outputFolder);

                // Run sequential detection.
                std::cout << "Running sequential detection...\n";

                double executionTime =
                    runSequentialBackgroundSubtraction(
                        frames,
                        background,
                        M,
                        threshold,
                        outputFolder
                    );

                // Count generated masks.
                std::vector<fs::path> masks =
                    getMaskFiles(outputFolder);

                std::cout << std::fixed
                          << std::setprecision(4);

                std::cout << "Execution time: "
                          << executionTime << " seconds\n";

                std::cout << "Expected masks: "
                          << detectionFrames << '\n';

                std::cout << "Generated masks: "
                          << masks.size() << '\n';

                // Verify the number of generated masks.
                if (static_cast<int>(masks.size()) != detectionFrames)
                {
                    std::cout << "ERROR: Mask count mismatch!\n";
                    allSuccessful = false;
                }
                else
                {
                    std::cout << "Mask count verified successfully.\n";
                }

                // Save beginning, middle, and end inspection masks.
                saveInspectionSamples(
                    sequence,
                    masks,
                    inspectionRoot
                );

                std::cout << "Mean background saved.\n";
                std::cout << "Inspection samples saved.\n";
                std::cout << "Sequence completed.\n\n";
            }
            catch (const std::exception& error)
            {
                std::cerr << "ERROR in " << sequence
                          << ": " << error.what() << '\n';

                allSuccessful = false;
            }
        }

        std::cout << "=====================================\n";

        if (allSuccessful)
        {
            std::cout << "All sequences completed successfully.\n";
        }
        else
        {
            std::cout << "Some sequences failed or had errors.\n";
        }

        std::cout << "=====================================\n";

        return allSuccessful ? 0 : 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FATAL ERROR: "
                  << error.what() << '\n';

        return 1;
    }
}