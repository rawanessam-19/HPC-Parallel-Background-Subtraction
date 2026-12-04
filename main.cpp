#include "ImageIO.h"
#include "Preprocessing.h"
#include "BackgroundSubtraction.h"
#include "OpenMP.h"

#include <omp.h>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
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
const std::vector<int> OPENMP_THREAD_COUNTS = { 1, 2, 4, 8 };
const int MEASURED_REPETITIONS = 5;
const double BACKGROUND_RATIO = 0.20;
const int DEFAULT_THRESHOLD = 30;

struct MedianTimes
{
    double computation = 0.0;
    double saving = 0.0;
    double total = 0.0;
};

std::vector<fs::path> getMaskFiles(const std::string& folder)
{
    std::vector<fs::path> files;
    if (!fs::exists(folder)) return files;

    for (const auto& entry : fs::directory_iterator(folder))
    {
        if (!entry.is_regular_file()) continue;
        const std::string extension = entry.path().extension().string();
        const std::string stem = entry.path().stem().string();
        if (extension == ".png" && stem.size() >= 5 &&
            stem.compare(stem.size() - 5, 5, "_mask") == 0)
            files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());
    return files;
}

void saveInspectionSamples(
    const std::string& sequence,
    const std::vector<fs::path>& masks,
    const std::string& inspectionRoot)
{
    if (masks.empty()) return;
    const fs::path folder = fs::path(inspectionRoot) / sequence;
    fs::create_directories(folder);
    fs::copy_file(masks.front(), folder / "beginning.png",
                  fs::copy_options::overwrite_existing);
    fs::copy_file(masks[masks.size() / 2], folder / "middle.png",
                  fs::copy_options::overwrite_existing);
    fs::copy_file(masks.back(), folder / "end.png",
                  fs::copy_options::overwrite_existing);
}

void verifyMaskCount(
    const std::string& label,
    const std::vector<fs::path>& masks,
    int expected,
    bool& allSuccessful)
{
    std::cout << label << " masks: " << masks.size()
              << " / " << expected << '\n';
    if (static_cast<int>(masks.size()) != expected)
    {
        std::cout << "ERROR: mask count mismatch.\n";
        allSuccessful = false;
    }
}

struct MaskComparisonResult
{
    std::size_t comparedMasks = 0;
    std::uint64_t comparedPixels = 0;
    std::uint64_t mismatchedPixels = 0;
    bool filenamesMatch = true;
    bool dimensionsMatch = true;

    bool matches() const
    {
        return filenamesMatch && dimensionsMatch &&
               mismatchedPixels == 0 && comparedMasks > 0;
    }
};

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

    for (std::size_t i = 0; i < sequentialMasks.size(); ++i)
    {
        if (sequentialMasks[i].filename() != openmpMasks[i].filename())
        {
            result.filenamesMatch = false;
            continue;
        }

        // OpenCV is used only to decode PNG files. Pixel comparison is manual.
        const cv::Mat seq = cv::imread(sequentialMasks[i].string(), cv::IMREAD_GRAYSCALE);
        const cv::Mat par = cv::imread(openmpMasks[i].string(), cv::IMREAD_GRAYSCALE);
        if (seq.empty() || par.empty())
        {
            result.dimensionsMatch = false;
            continue;
        }
        if (seq.rows != par.rows || seq.cols != par.cols)
        {
            result.dimensionsMatch = false;
            continue;
        }

        ++result.comparedMasks;
        for (int row = 0; row < seq.rows; ++row)
        {
            const unsigned char* a = seq.ptr<unsigned char>(row);
            const unsigned char* b = par.ptr<unsigned char>(row);
            for (int col = 0; col < seq.cols; ++col)
            {
                ++result.comparedPixels;
                if (a[col] != b[col]) ++result.mismatchedPixels;
            }
        }
    }
    return result;
}

double median(std::vector<double> values)
{
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 1) return values[middle];
    return (values[middle - 1] + values[middle]) / 2.0;
}

MedianTimes calculateMedians(const std::vector<ExecutionTimes>& runs)
{
    std::vector<double> computation, saving, total;
    for (const ExecutionTimes& run : runs)
    {
        computation.push_back(run.computationSeconds);
        saving.push_back(run.savingSeconds);
        total.push_back(run.totalSeconds);
    }
    return { median(computation), median(saving), median(total) };
}

int main(int argc, char* argv[])
{
    try
    {
        int threshold = DEFAULT_THRESHOLD;
        double backgroundRatio = BACKGROUND_RATIO;
        if (argc >= 2) threshold = std::stoi(argv[1]);
        if (argc >= 3) backgroundRatio = std::stod(argv[2]);

        if (threshold < 0 || threshold > 255)
            throw std::runtime_error("Threshold must be between 0 and 255.");
        if (backgroundRatio <= 0.0 || backgroundRatio >= 1.0)
            throw std::runtime_error("Background ratio must be between 0 and 1.");

        omp_set_dynamic(0);

        const std::string datasetRoot = "datasets/baseline";
        const std::string outputRoot = "output";
        const std::string resultsRoot = "results";
        const std::string sequentialRoot = outputRoot + "/sequential";
        const std::string sequentialBackgroundRoot = outputRoot + "/preprocessing";
        const std::string scalingRoot = outputRoot + "/openmp_scaling";
        const std::string inspectionRoot = outputRoot + "/inspection";

        fs::create_directories(resultsRoot);
        const std::string performanceCsvPath =
            resultsRoot + "/openmp_thread_scaling_and_performance_analysis.csv";
        const std::string comparisonCsvPath =
            resultsRoot + "/sequential_openmp_pixel_comparison.csv";

        std::ofstream performanceCsv(performanceCsvPath, std::ios::trunc);
        std::ofstream comparisonCsv(comparisonCsvPath, std::ios::trunc);
        if (!performanceCsv || !comparisonCsv)
            throw std::runtime_error("Could not create results CSV files.");

        performanceCsv
            << "Sequence,Threads,Measured_Repetitions,Sequential_Median_Compute_s,"
            << "Sequential_Median_Save_s,Sequential_Median_Total_s,"
            << "OpenMP_Median_Compute_s,OpenMP_Median_Save_s,OpenMP_Median_Total_s,"
            << "Compute_Speedup,End_to_End_Speedup,Parallel_Efficiency_Percent,"
            << "Expected_Masks,Generated_Masks,Pixel_Comparison\n";
        comparisonCsv
            << "Sequence,Threads,Compared_Masks,Compared_Pixels,Mismatched_Pixels,"
            << "Filename_Match,Dimensions_Match,Pixel_Identical\n";

        std::cout << "====================================================\n"
                  << " Sequential + OpenMP Performance Experiments\n"
                  << "====================================================\n"
                  << "Threshold: " << threshold << '\n'
                  << "Background ratio: " << backgroundRatio * 100.0 << "%\n"
                  << "Warm-up runs: 1 | Measured runs: " << MEASURED_REPETITIONS << '\n'
                  << "Timing: computation, image saving, and total separately\n\n";

        bool allSuccessful = true;

        for (const std::string& sequence : SEQUENCES)
        {
            std::cout << "\n----------------------------------------------------\n"
                      << "Sequence: " << sequence << '\n'
                      << "----------------------------------------------------\n";
            try
            {
                const std::vector<GrayImage> frames =
                    loadImages(datasetRoot + "/" + sequence + "/input");
                const int totalFrames = static_cast<int>(frames.size());
                if (totalFrames == 0)
                    throw std::runtime_error("No input images were loaded.");

                const int backgroundFrames =
                    static_cast<int>(totalFrames * backgroundRatio);
                if (backgroundFrames <= 0 || backgroundFrames >= totalFrames)
                    throw std::runtime_error("Invalid number of background frames.");
                const int expectedMasks = totalFrames - backgroundFrames;

                std::cout << "Frames: " << totalFrames
                          << " | Background: " << backgroundFrames
                          << " | Detection: " << expectedMasks << '\n';

                const std::vector<float> sequentialBackground =
                    calculateMeanBackground(frames, backgroundFrames);
                const GrayImage backgroundImage = backgroundToImage(
                    sequentialBackground, frames[0].width, frames[0].height);
                fs::create_directories(sequentialBackgroundRoot + "/" + sequence);
                saveImage(backgroundImage, sequentialBackgroundRoot + "/" +
                          sequence + "/mean_background.png");

                // Sequential: one warm-up, then five measured repetitions.
                std::cout << "Sequential warm-up...\n";
                const std::string seqWarmupFolder =
                    sequentialRoot + "/" + sequence + "_warmup_temp";
                fs::remove_all(seqWarmupFolder);
                runSequentialBackgroundSubtraction(
                    frames, sequentialBackground, backgroundFrames,
                    threshold, seqWarmupFolder);
                fs::remove_all(seqWarmupFolder);

                std::vector<ExecutionTimes> sequentialRuns;
                const std::string sequentialFolder = sequentialRoot + "/" + sequence;
                for (int repetition = 1; repetition <= MEASURED_REPETITIONS; ++repetition)
                {
                    fs::remove_all(sequentialFolder);
                    const ExecutionTimes times = runSequentialBackgroundSubtraction(
                        frames, sequentialBackground, backgroundFrames,
                        threshold, sequentialFolder);
                    sequentialRuns.push_back(times);
                    std::cout << "Sequential run " << repetition
                              << ": compute=" << times.computationSeconds
                              << "s, save=" << times.savingSeconds
                              << "s, total=" << times.totalSeconds << "s\n";
                }
                const MedianTimes sequentialMedian = calculateMedians(sequentialRuns);
                const std::vector<fs::path> sequentialMasks = getMaskFiles(sequentialFolder);
                verifyMaskCount("Sequential", sequentialMasks, expectedMasks, allSuccessful);
                saveInspectionSamples(sequence, sequentialMasks, inspectionRoot);

                std::cout << "Sequential median: compute=" << sequentialMedian.computation
                          << "s, save=" << sequentialMedian.saving
                          << "s, total=" << sequentialMedian.total << "s\n";

                for (const int threadCount : OPENMP_THREAD_COUNTS)
                {
                    std::cout << "\nOpenMP with " << threadCount << " thread(s)\n";
                    omp_set_num_threads(threadCount);
                    const std::vector<float> openmpBackground =
                        calculateMeanBackgroundOpenMP(frames, backgroundFrames, threadCount);

                    bool backgroundsMatch =
                        sequentialBackground.size() == openmpBackground.size();
                    if (backgroundsMatch)
                    {
                        for (std::size_t p = 0; p < sequentialBackground.size(); ++p)
                        {
                            if (std::fabs(sequentialBackground[p] - openmpBackground[p]) > 1e-6f)
                            {
                                backgroundsMatch = false;
                                break;
                            }
                        }
                    }
                    if (!backgroundsMatch)
                    {
                        allSuccessful = false;
                        std::cout << "WARNING: OpenMP background differs from Sequential.\n";
                    }

                    const std::string openmpFolder = scalingRoot + "/" + sequence +
                        "/threads_" + std::to_string(threadCount);
                    const std::string warmupFolder = openmpFolder + "_warmup_temp";

                    // One unmeasured warm-up, then five measured repetitions.
                    fs::remove_all(warmupFolder);
                    runOpenMPBackgroundSubtraction(
                        frames, openmpBackground, backgroundFrames,
                        threshold, threadCount, warmupFolder);
                    fs::remove_all(warmupFolder);

                    std::vector<ExecutionTimes> openmpRuns;
                    for (int repetition = 1; repetition <= MEASURED_REPETITIONS; ++repetition)
                    {
                        // The final repetition remains in openmpFolder for mask verification.
                        fs::remove_all(openmpFolder);
                        const ExecutionTimes times = runOpenMPBackgroundSubtraction(
                            frames, openmpBackground, backgroundFrames,
                            threshold, threadCount, openmpFolder);
                        openmpRuns.push_back(times);
                        std::cout << "OpenMP run " << repetition
                                  << ": compute=" << times.computationSeconds
                                  << "s, save=" << times.savingSeconds
                                  << "s, total=" << times.totalSeconds << "s\n";
                    }

                    const MedianTimes openmpMedian = calculateMedians(openmpRuns);
                    const std::vector<fs::path> openmpMasks = getMaskFiles(openmpFolder);
                    verifyMaskCount("OpenMP", openmpMasks, expectedMasks, allSuccessful);

                    const MaskComparisonResult comparison =
                        compareMaskFolders(sequentialMasks, openmpMasks);
                    const bool pixelIdentical = comparison.matches();
                    if (!pixelIdentical) allSuccessful = false;

                    const double computeSpeedup = openmpMedian.computation > 0.0
                        ? sequentialMedian.computation / openmpMedian.computation : 0.0;
                    const double totalSpeedup = openmpMedian.total > 0.0
                        ? sequentialMedian.total / openmpMedian.total : 0.0;
                    const double efficiency =
                        (computeSpeedup / threadCount) * 100.0;

                    performanceCsv
                        << sequence << ',' << threadCount << ',' << MEASURED_REPETITIONS << ','
                        << std::setprecision(10)
                        << sequentialMedian.computation << ','
                        << sequentialMedian.saving << ','
                        << sequentialMedian.total << ','
                        << openmpMedian.computation << ','
                        << openmpMedian.saving << ','
                        << openmpMedian.total << ','
                        << computeSpeedup << ',' << totalSpeedup << ','
                        << efficiency << ',' << expectedMasks << ','
                        << openmpMasks.size() << ','
                        << (pixelIdentical ? "MATCH" : "MISMATCH") << '\n';

                    comparisonCsv
                        << sequence << ',' << threadCount << ','
                        << comparison.comparedMasks << ','
                        << comparison.comparedPixels << ','
                        << comparison.mismatchedPixels << ','
                        << (comparison.filenamesMatch ? "YES" : "NO") << ','
                        << (comparison.dimensionsMatch ? "YES" : "NO") << ','
                        << (pixelIdentical ? "YES" : "NO") << '\n';

                    std::cout << "OpenMP median: compute=" << openmpMedian.computation
                              << "s, save=" << openmpMedian.saving
                              << "s, total=" << openmpMedian.total << "s\n"
                              << "Compute speedup: " << computeSpeedup << "x"
                              << " | End-to-end speedup: " << totalSpeedup << "x"
                              << " | Compute efficiency: " << efficiency << "%\n"
                              << "Pixel comparison: "
                              << (pixelIdentical ? "IDENTICAL" : "MISMATCH")
                              << " | mismatched pixels: "
                              << comparison.mismatchedPixels << '\n';
                }
            }
            catch (const std::exception& error)
            {
                std::cerr << "ERROR in " << sequence << ": "
                          << error.what() << '\n';
                allSuccessful = false;
            }
        }

        performanceCsv.close();
        comparisonCsv.close();

        std::cout << "\n====================================================\n"
                  << "All experiments finished.\n"
                  << "Performance CSV: " << performanceCsvPath << '\n'
                  << "Pixel comparison CSV: " << comparisonCsvPath << '\n'
                  << "OpenMP masks: output/openmp_scaling/<sequence>/threads_<N>/\n"
                  << (allSuccessful ? "All checks passed.\n" : "Some checks failed. Review the CSV files.\n")
                  << "====================================================\n";
        return allSuccessful ? 0 : 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FATAL ERROR: " << error.what() << '\n';
        return 1;
    }
}
