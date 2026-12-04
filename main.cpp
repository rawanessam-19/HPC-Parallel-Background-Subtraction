#include "ImageIO.h"
#include "Preprocessing.h"
#include "BackgroundSubtraction.h"
#include "OpenMP.h"

#include <omp.h>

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

std::vector<fs::path> getMaskFiles(const std::string& folder)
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

        const std::string extension = entry.path().extension().string();
        const std::string stem = entry.path().stem().string();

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

    const fs::path sequenceFolder =
        fs::path(inspectionRoot) / sequence;

    fs::create_directories(sequenceFolder);

    fs::copy_file(
        masks.front(),
        sequenceFolder / "beginning.png",
        fs::copy_options::overwrite_existing
    );

    fs::copy_file(
        masks[masks.size() / 2],
        sequenceFolder / "middle.png",
        fs::copy_options::overwrite_existing
    );

    fs::copy_file(
        masks.back(),
        sequenceFolder / "end.png",
        fs::copy_options::overwrite_existing
    );
}

void verifyMaskCount(
    const std::string& implementation,
    const std::vector<fs::path>& masks,
    int expectedCount,
    bool& allSuccessful
)
{
    std::cout << implementation << " expected masks: "
              << expectedCount << '\n';
    std::cout << implementation << " generated masks: "
              << masks.size() << '\n';

    if (static_cast<int>(masks.size()) != expectedCount)
    {
        std::cout << "ERROR: " << implementation
                  << " mask count mismatch!\n";
        allSuccessful = false;
    }
    else
    {
        std::cout << implementation
                  << " mask count verified successfully.\n";
    }
}

int main(int argc, char* argv[])
{
    try
    {
        int threshold = DEFAULT_THRESHOLD;
        double backgroundRatio = BACKGROUND_RATIO;
        int numThreads = omp_get_max_threads();

        if (argc >= 2)
        {
            threshold = std::stoi(argv[1]);
        }

        if (argc >= 3)
        {
            backgroundRatio = std::stod(argv[2]);
        }

        if (argc >= 4)
        {
            numThreads = std::stoi(argv[3]);
        }

        if (threshold < 0 || threshold > 255)
        {
            throw std::runtime_error("Threshold must be between 0 and 255.");
        }

        if (backgroundRatio <= 0.0 || backgroundRatio >= 1.0)
        {
            throw std::runtime_error("Background ratio must be between 0 and 1.");
        }

        if (numThreads <= 0)
        {
            throw std::runtime_error("Thread count must be greater than zero.");
        }

        omp_set_dynamic(0);
        omp_set_num_threads(numThreads);

        const std::string datasetRoot = "datasets/baseline";
        const std::string outputRoot = "output";

        const std::string preprocessingRoot =
            outputRoot + "/preprocessing";

        const std::string sequentialRoot =
            outputRoot + "/sequential";

        const std::string openmpPreprocessingRoot =
            outputRoot + "/preprocessing_openmp";

        const std::string openmpRoot =
            outputRoot + "/openmp";

        const std::string inspectionRoot =
            outputRoot + "/inspection";

        const std::string openmpInspectionRoot =
            outputRoot + "/inspection_openmp";

        std::cout << "=====================================\n";
        std::cout << " Sequential + OpenMP Background Subtraction\n";
        std::cout << "=====================================\n";
        std::cout << "Threshold: " << threshold << '\n';
        std::cout << "Background ratio: "
                  << backgroundRatio * 100.0 << "%\n";
        std::cout << "OpenMP threads: " << numThreads << "\n\n";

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

                const std::string sequentialFolder =
                    sequentialRoot + "/" + sequence;

                const std::string sequentialBackgroundFolder =
                    preprocessingRoot + "/" + sequence;

                const std::string openmpFolder =
                    openmpRoot + "/" + sequence;

                const std::string openmpBackgroundFolder =
                    openmpPreprocessingRoot + "/" + sequence;

                // Load the input frames once. Both implementations use
                // exactly the same images and frame order.
                std::cout << "Loading images...\n";

                const std::vector<GrayImage> frames =
                    loadImages(inputFolder);

                const int totalFrames =
                    static_cast<int>(frames.size());

                if (totalFrames == 0)
                {
                    throw std::runtime_error("No images were loaded.");
                }

                const int M =
                    static_cast<int>(totalFrames * backgroundRatio);

                if (M <= 0 || M >= totalFrames)
                {
                    throw std::runtime_error(
                        "Invalid number of background frames."
                    );
                }

                const int detectionFrames = totalFrames - M;

                std::cout << "Total frames: " << totalFrames << '\n';
                std::cout << "Background frames (M): " << M << '\n';
                std::cout << "Detection frames: " << detectionFrames << '\n';
                std::cout << "Image dimensions: "
                          << frames[0].width << " x "
                          << frames[0].height << "\n\n";

                // -------------------------------------------------
                // 1. SEQUENTIAL IMPLEMENTATION
                // -------------------------------------------------
                std::cout << "========== SEQUENTIAL ==========\n";
                std::cout << "Calculating sequential mean background...\n";

                const std::vector<float> sequentialBackground =
                    calculateMeanBackground(frames, M);

                const GrayImage sequentialBackgroundImage =
                    backgroundToImage(
                        sequentialBackground,
                        frames[0].width,
                        frames[0].height
                    );

                fs::create_directories(sequentialBackgroundFolder);

                saveImage(
                    sequentialBackgroundImage,
                    sequentialBackgroundFolder + "/mean_background.png"
                );

                if (fs::exists(sequentialFolder))
                {
                    fs::remove_all(sequentialFolder);
                }

                fs::create_directories(sequentialFolder);

                std::cout << "Running sequential detection...\n";

                const double sequentialTime =
                    runSequentialBackgroundSubtraction(
                        frames,
                        sequentialBackground,
                        M,
                        threshold,
                        sequentialFolder
                    );

                const std::vector<fs::path> sequentialMasks =
                    getMaskFiles(sequentialFolder);

                std::cout << std::fixed << std::setprecision(4);
                std::cout << "Sequential detection and saving time: "
                          << sequentialTime << " seconds\n";

                verifyMaskCount(
                    "Sequential",
                    sequentialMasks,
                    detectionFrames,
                    allSuccessful
                );

                saveInspectionSamples(
                    sequence,
                    sequentialMasks,
                    inspectionRoot
                );

                // -------------------------------------------------
                // 2. OPENMP IMPLEMENTATION
                // -------------------------------------------------
                std::cout << "\n========== OPENMP ==========\n";
                std::cout << "Calculating OpenMP mean background...\n";

                const std::vector<float> openmpBackground =
                    calculateMeanBackgroundOpenMP(
                        frames,
                        M,
                        numThreads
                    );

                const GrayImage openmpBackgroundImage =
                    backgroundToImage(
                        openmpBackground,
                        frames[0].width,
                        frames[0].height
                    );

                fs::create_directories(openmpBackgroundFolder);

                saveImage(
                    openmpBackgroundImage,
                    openmpBackgroundFolder + "/mean_background.png"
                );

                if (fs::exists(openmpFolder))
                {
                    fs::remove_all(openmpFolder);
                }

                fs::create_directories(openmpFolder);

                std::cout << "Running OpenMP detection...\n";

                const double openmpTime =
                    runOpenMPBackgroundSubtraction(
                        frames,
                        openmpBackground,
                        M,
                        threshold,
                        numThreads,
                        openmpFolder
                    );

                const std::vector<fs::path> openmpMasks =
                    getMaskFiles(openmpFolder);

                std::cout << "OpenMP detection and saving time: "
                          << openmpTime << " seconds\n";

                verifyMaskCount(
                    "OpenMP",
                    openmpMasks,
                    detectionFrames,
                    allSuccessful
                );

                saveInspectionSamples(
                    sequence,
                    openmpMasks,
                    openmpInspectionRoot
                );

                // The two mean backgrounds should be identical up to
                // floating-point representation; masks should match.
                if (sequentialBackground.size() != openmpBackground.size())
                {
                    std::cout << "ERROR: Background vector sizes differ.\n";
                    allSuccessful = false;
                }
                else
                {
                    bool backgroundsMatch = true;

                    for (size_t i = 0; i < sequentialBackground.size(); i++)
                    {
                        if (sequentialBackground[i] != openmpBackground[i])
                        {
                            backgroundsMatch = false;
                            break;
                        }
                    }

                    std::cout << "Mean background comparison: "
                              << (backgroundsMatch ? "MATCH" : "DIFFER")
                              << '\n';

                    if (!backgroundsMatch)
                    {
                        allSuccessful = false;
                    }
                }

                std::cout << "Sequential and OpenMP completed for "
                          << sequence << ".\n\n";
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
            std::cout << "All Sequential and OpenMP runs completed successfully.\n";
        }
        else
        {
            std::cout << "Some sequences failed or need checking.\n";
        }

        std::cout << "=====================================\n";

        return allSuccessful ? 0 : 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FATAL ERROR: " << error.what() << '\n';
        return 1;
    }
}
