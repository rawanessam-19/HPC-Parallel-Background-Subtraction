
#include "include/ImageIO.h"
#include "include/Preprocessing.h"
#include "include/BackgroundSubtraction.h"
#include "include/OpenMP.h"

#include <omp.h>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

const std::vector<std::string> SEQUENCES = {
    "highway", "office", "pedestrians", "PETS2006"
};

const std::vector<int> THREAD_COUNTS = {1, 2, 4, 8};

const int MEASURED_REPETITIONS = 5;
const double BACKGROUND_RATIO = 0.20;
const int THRESHOLD = 30;

struct MedianTimes
{
    double computation = 0.0;
    double saving = 0.0;
    double total = 0.0;
};

struct MaskComparisonResult
{
    size_t comparedMasks = 0;
    uint64_t comparedPixels = 0;
    uint64_t mismatchedPixels = 0;

    bool filenamesMatch = true;
    bool dimensionsMatch = true;

    bool matches() const
    {
        return filenamesMatch &&
               dimensionsMatch &&
               mismatchedPixels == 0 &&
               comparedMasks > 0;
    }
};

double median(std::vector<double> values)
{
    if (values.empty())
        return 0.0;

    std::sort(values.begin(), values.end());

    const size_t middle = values.size() / 2;

    if (values.size() % 2 == 1)
        return values[middle];

    return (values[middle - 1] + values[middle]) / 2.0;
}

MedianTimes calculateMedians(
    const std::vector<ExecutionTimes>& runs)
{
    std::vector<double> computation;
    std::vector<double> saving;
    std::vector<double> total;

    for (const ExecutionTimes& run : runs)
    {
        computation.push_back(run.computationSeconds);
        saving.push_back(run.savingSeconds);
        total.push_back(run.totalSeconds);
    }

    return {
        median(computation),
        median(saving),
        median(total)
    };
}

std::vector<fs::path> getMaskFiles(const std::string& folder)
{
    std::vector<fs::path> files;

    if (!fs::exists(folder))
        return files;

    for (const auto& entry : fs::directory_iterator(folder))
    {
        if (!entry.is_regular_file())
            continue;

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

MaskComparisonResult compareMaskFolders(
    const std::vector<fs::path>& sequentialMasks,
    const std::vector<fs::path>& openmpMasks)
{
    MaskComparisonResult result;

    if (sequentialMasks.size() != openmpMasks.size())
    {
        result.filenamesMatch = false;
        return result;
    }

    for (size_t i = 0; i < sequentialMasks.size(); ++i)
    {
        if (sequentialMasks[i].filename() !=
            openmpMasks[i].filename())
        {
            result.filenamesMatch = false;
            continue;
        }

        // OpenCV is used only to read/decode the saved PNG masks.
        const cv::Mat sequential = cv::imread(
            sequentialMasks[i].string(),
            cv::IMREAD_GRAYSCALE);

        const cv::Mat openmp = cv::imread(
            openmpMasks[i].string(),
            cv::IMREAD_GRAYSCALE);

        if (sequential.empty() || openmp.empty() ||
            sequential.rows != openmp.rows ||
            sequential.cols != openmp.cols)
        {
            result.dimensionsMatch = false;
            continue;
        }

        ++result.comparedMasks;

        // Manual C++ pixel-by-pixel comparison.
        for (int row = 0; row < sequential.rows; ++row)
        {
            const unsigned char* a =
                sequential.ptr<unsigned char>(row);

            const unsigned char* b =
                openmp.ptr<unsigned char>(row);

            for (int col = 0; col < sequential.cols; ++col)
            {
                ++result.comparedPixels;

                if (a[col] != b[col])
                    ++result.mismatchedPixels;
            }
        }
    }

    return result;
}

int main()
{
    try
    {
        omp_set_dynamic(0);

        const std::string datasetRoot = "datasets/baseline";
        const std::string sequentialRoot = "output/sequential";
        const std::string openmpRoot = "output/openmp_scaling";
        const std::string resultsRoot = "results";

        fs::create_directories(resultsRoot);

        const std::string performanceCsvPath =
            resultsRoot +
            "/openmp_thread_scaling_and_performance_analysis.csv";

        const std::string comparisonCsvPath =
            resultsRoot +
            "/sequential_openmp_pixel_comparison.csv";

        std::ofstream performanceCsv(
            performanceCsvPath, std::ios::trunc);

        std::ofstream comparisonCsv(
            comparisonCsvPath, std::ios::trunc);

        if (!performanceCsv || !comparisonCsv)
            throw std::runtime_error("Could not create CSV files.");

        performanceCsv
            << "Sequence,Threads,Measured_Repetitions,"
            << "Sequential_Median_Compute_s,"
            << "Sequential_Median_Save_s,"
            << "Sequential_Median_Total_s,"
            << "OpenMP_Median_Compute_s,"
            << "OpenMP_Median_Save_s,"
            << "OpenMP_Median_Total_s,"
            << "Compute_Speedup,"
            << "End_to_End_Speedup,"
            << "Parallel_Efficiency_Percent,"
            << "Expected_Masks,"
            << "Generated_Masks,"
            << "Pixel_Comparison\n";

        comparisonCsv
            << "Sequence,Threads,Compared_Masks,"
            << "Compared_Pixels,Mismatched_Pixels,"
            << "Filename_Match,Dimensions_Match,"
            << "Pixel_Identical\n";

        bool allSuccessful = true;

        std::cout
            << "============================================\n"
            << " Sequential vs OpenMP\n"
            << " OpenMP Parallel Implementation\n"
            << "============================================\n"
            << "Warm-up runs: 1\n"
            << "Measured runs: " << MEASURED_REPETITIONS << "\n"
            << "Threshold: " << THRESHOLD << "\n"
            << "Background ratio: "
            << BACKGROUND_RATIO * 100.0 << "%\n";

        for (const std::string& sequence : SEQUENCES)
        {
            std::cout
                << "\n--------------------------------------------\n"
                << "Sequence: " << sequence << "\n"
                << "--------------------------------------------\n";

            try
            {
                const std::vector<GrayImage> frames =
                    loadImages(
                        datasetRoot + "/" + sequence + "/input");

                if (frames.empty())
                    throw std::runtime_error(
                        "No input frames were loaded.");

                const int totalFrames =
                    static_cast<int>(frames.size());

                const int backgroundFrames =
                    static_cast<int>(
                        totalFrames * BACKGROUND_RATIO);

                const int expectedMasks =
                    totalFrames - backgroundFrames;

                // Calculate one common background model.
                const std::vector<float> background =
                    calculateMeanBackground(
                        frames, backgroundFrames);

                // --------------------------------
                // Sequential baseline
                // --------------------------------

                const std::string sequentialFolder =
                    sequentialRoot + "/" + sequence;

                const std::string sequentialWarmup =
                    sequentialFolder + "_warmup_temp";

                fs::remove_all(sequentialWarmup);

                runSequentialBackgroundSubtraction(
                    frames,
                    background,
                    backgroundFrames,
                    THRESHOLD,
                    sequentialWarmup);

                fs::remove_all(sequentialWarmup);

                std::vector<ExecutionTimes> sequentialRuns;

                for (int repetition = 1;
                     repetition <= MEASURED_REPETITIONS;
                     ++repetition)
                {
                    fs::remove_all(sequentialFolder);

                    const ExecutionTimes times =
                        runSequentialBackgroundSubtraction(
                            frames,
                            background,
                            backgroundFrames,
                            THRESHOLD,
                            sequentialFolder);

                    sequentialRuns.push_back(times);

                    std::cout
                        << "Sequential run " << repetition
                        << ": compute="
                        << times.computationSeconds
                        << "s, save="
                        << times.savingSeconds
                        << "s, total="
                        << times.totalSeconds << "s\n";
                }

                const MedianTimes sequentialMedian =
                    calculateMedians(sequentialRuns);

                const std::vector<fs::path> sequentialMasks =
                    getMaskFiles(sequentialFolder);

                if (static_cast<int>(sequentialMasks.size()) !=
                    expectedMasks)
                {
                    throw std::runtime_error(
                        "Sequential mask count is incorrect.");
                }

                std::cout
                    << "Sequential median: compute="
                    << sequentialMedian.computation
                    << "s, save="
                    << sequentialMedian.saving
                    << "s, total="
                    << sequentialMedian.total << "s\n";

                // --------------------------------
                // OpenMP experiments
                // --------------------------------

                for (const int threadCount : THREAD_COUNTS)
                {
                    const std::string outputFolder =
                        openmpRoot + "/" + sequence +
                        "/threads_" + std::to_string(threadCount);

                    const std::string warmupFolder =
                        outputFolder + "_warmup_temp";

                    // One warm-up run.
                    fs::remove_all(warmupFolder);

                    runOpenMPPixelBackgroundSubtraction(
                        frames,
                        background,
                        backgroundFrames,
                        THRESHOLD,
                        threadCount,
                        warmupFolder);

                    fs::remove_all(warmupFolder);

                    std::vector<ExecutionTimes> openmpRuns;

                    // Five measured runs.
                    for (int repetition = 1;
                         repetition <= MEASURED_REPETITIONS;
                         ++repetition)
                    {
                        fs::remove_all(outputFolder);

                        const ExecutionTimes times =
                            runOpenMPPixelBackgroundSubtraction(
                                frames,
                                background,
                                backgroundFrames,
                                THRESHOLD,
                                threadCount,
                                outputFolder);

                        openmpRuns.push_back(times);

                        std::cout
                            << "OpenMP (" << threadCount
                            << " threads) run " << repetition
                            << ": compute="
                            << times.computationSeconds
                            << "s, save="
                            << times.savingSeconds
                            << "s, total="
                            << times.totalSeconds << "s\n";
                    }

                    const MedianTimes openmpMedian =
                        calculateMedians(openmpRuns);

                    const std::vector<fs::path> openmpMasks =
                        getMaskFiles(outputFolder);

                    const MaskComparisonResult comparison =
                        compareMaskFolders(
                            sequentialMasks,
                            openmpMasks);

                    const bool identical = comparison.matches();

                    if (static_cast<int>(openmpMasks.size()) !=
                            expectedMasks ||
                        !identical)
                    {
                        allSuccessful = false;
                    }

                    const double computeSpeedup =
                        openmpMedian.computation > 0.0
                        ? sequentialMedian.computation /
                          openmpMedian.computation
                        : 0.0;

                    const double totalSpeedup =
                        openmpMedian.total > 0.0
                        ? sequentialMedian.total /
                          openmpMedian.total
                        : 0.0;

                    const double efficiency =
                        (computeSpeedup / threadCount) * 100.0;

                    performanceCsv
                        << sequence << ','
                        << threadCount << ','
                        << MEASURED_REPETITIONS << ','
                        << std::setprecision(10)
                        << sequentialMedian.computation << ','
                        << sequentialMedian.saving << ','
                        << sequentialMedian.total << ','
                        << openmpMedian.computation << ','
                        << openmpMedian.saving << ','
                        << openmpMedian.total << ','
                        << computeSpeedup << ','
                        << totalSpeedup << ','
                        << efficiency << ','
                        << expectedMasks << ','
                        << openmpMasks.size() << ','
                        << (identical ? "YES" : "NO")
                        << '\n';

                    comparisonCsv
                        << sequence << ','
                        << threadCount << ','
                        << comparison.comparedMasks << ','
                        << comparison.comparedPixels << ','
                        << comparison.mismatchedPixels << ','
                        << (comparison.filenamesMatch ? "YES" : "NO")
                        << ','
                        << (comparison.dimensionsMatch ? "YES" : "NO")
                        << ','
                        << (identical ? "YES" : "NO")
                        << '\n';

                    std::cout
                        << "\nOpenMP (" << threadCount
                        << " threads) median:\n"
                        << "Compute: " << openmpMedian.computation
                        << "s\n"
                        << "Save: " << openmpMedian.saving
                        << "s\n"
                        << "Total: " << openmpMedian.total
                        << "s\n"
                        << "Compute speedup: "
                        << computeSpeedup << "x\n"
                        << "End-to-end speedup: "
                        << totalSpeedup << "x\n"
                        << "Compared masks: "
                        << comparison.comparedMasks << "\n"
                        << "Mismatched pixels: "
                        << comparison.mismatchedPixels << "\n"
                        << "Pixel identical: "
                        << (identical ? "YES" : "NO")
                        << "\n";
                }
            }
            catch (const std::exception& error)
            {
                std::cerr
                    << "ERROR in " << sequence << ": "
                    << error.what() << '\n';

                allSuccessful = false;
            }
        }

        performanceCsv.close();
        comparisonCsv.close();

        std::cout
            << "\n============================================\n"
            << "Experiments completed.\n"
            << "Performance CSV: "
            << performanceCsvPath << '\n'
            << "Pixel comparison CSV: "
            << comparisonCsvPath << '\n'
            << (allSuccessful
                ? "All checks passed.\n"
                : "Some checks failed. Review the CSV files.\n")
            << "============================================\n";

        return allSuccessful ? 0 : 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FATAL ERROR: "
                  << error.what() << '\n';

        return 1;
    }
}
