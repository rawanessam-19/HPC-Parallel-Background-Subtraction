#include "include/ImageIO.h"
#include "include/Preprocessing.h"
#include "include/BackgroundSubtraction.h"
#include "include/OpenMP.h"

#include <omp.h>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

// =====================================================
// Run configuration (all overridable from the command line)
// =====================================================
struct Config
{
    std::string datasetRoot = "datasets/baseline";
    std::vector<std::string> sequences =
        {"highway", "office", "pedestrians", "PETS2006"};
    std::vector<int> threadCounts = {1, 2, 4, 8};
    int repetitions = 5;
    double backgroundRatio = 0.20;
    int threshold = 30;
};

void printUsage()
{
    std::cout
        << "Usage: main.exe [options]\n"
        << "  --dataset <path>        dataset root (default datasets/baseline)\n"
        << "  --sequences a,b,c       sequence folder names\n"
        << "  --threads 1,2,4,8       OpenMP thread counts to test\n"
        << "  --reps <n>              measured repetitions (default 5)\n"
        << "  --ratio <r>             background frame ratio (default 0.20)\n"
        << "  --threshold <th>        foreground threshold (default 30)\n"
        << "Example: main.exe --sequences highway --threads 1,2,4,6,8,12\n";
}

std::vector<std::string> splitCsv(const std::string& text)
{
    std::vector<std::string> items;
    std::stringstream stream(text);
    std::string item;

    while (std::getline(stream, item, ','))
    {
        if (!item.empty())
            items.push_back(item);
    }

    return items;
}

Config parseArgs(int argc, char* argv[])
{
    Config cfg;

    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];

        if (arg == "--help" || arg == "-h")
        {
            printUsage();
            std::exit(0);
        }

        if (i + 1 >= argc)
            throw std::runtime_error("Missing value for " + arg);

        const std::string value = argv[++i];

        if (arg == "--dataset")
            cfg.datasetRoot = value;
        else if (arg == "--sequences")
            cfg.sequences = splitCsv(value);
        else if (arg == "--threads")
        {
            cfg.threadCounts.clear();
            for (const std::string& t : splitCsv(value))
                cfg.threadCounts.push_back(std::stoi(t));
        }
        else if (arg == "--reps")
            cfg.repetitions = std::stoi(value);
        else if (arg == "--ratio")
            cfg.backgroundRatio = std::stod(value);
        else if (arg == "--threshold")
            cfg.threshold = std::stoi(value);
        else
            throw std::runtime_error("Unknown option: " + arg);
    }

    if (cfg.sequences.empty() || cfg.threadCounts.empty())
        throw std::runtime_error("Need at least one sequence and one thread count.");

    for (int t : cfg.threadCounts)
        if (t <= 0)
            throw std::runtime_error("Thread counts must be positive.");

    if (cfg.repetitions <= 0)
        throw std::runtime_error("--reps must be positive.");

    if (cfg.backgroundRatio <= 0.0 || cfg.backgroundRatio >= 1.0)
        throw std::runtime_error("--ratio must be between 0 and 1.");

    return cfg;
}

// =====================================================
// Timing helpers
// =====================================================
struct RunTimes
{
    double background = 0.0;   // background estimation
    double compute = 0.0;      // foreground detection + threshold
    double saving = 0.0;       // writing masks
    double total = 0.0;        // detection + saving (as before)

    double algorithm() const { return background + compute; }
    double endToEnd() const { return background + total; }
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

RunTimes medianTimes(const std::vector<RunTimes>& runs)
{
    std::vector<double> bg, comp, save, total;

    for (const RunTimes& r : runs)
    {
        bg.push_back(r.background);
        comp.push_back(r.compute);
        save.push_back(r.saving);
        total.push_back(r.total);
    }

    RunTimes m;
    m.background = median(bg);
    m.compute = median(comp);
    m.saving = median(save);
    m.total = median(total);
    return m;
}

// Median of a per-run total, e.g. medianOf(runs, &RunTimes::algorithm).
// The median of a sum is not the sum of the medians, so totals are
// computed per run first.
double medianOf(const std::vector<RunTimes>& runs, double (RunTimes::*total)() const)
{
    std::vector<double> values;
    for (const RunTimes& r : runs)
        values.push_back((r.*total)());
    return median(values);
}

double secondsSince(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

double safeDiv(double a, double b)
{
    return b > 0.0 ? a / b : 0.0;
}

// =====================================================
// Mask comparison (unchanged logic)
// =====================================================
struct MaskComparisonResult
{
    size_t comparedMasks = 0;
    uint64_t comparedPixels = 0;
    uint64_t mismatchedPixels = 0;
    bool filenamesMatch = true;
    bool dimensionsMatch = true;

    bool matches() const
    {
        return filenamesMatch && dimensionsMatch &&
               mismatchedPixels == 0 && comparedMasks > 0;
    }
};

std::vector<fs::path> getMaskFiles(const std::string& folder)
{
    std::vector<fs::path> files;

    if (!fs::exists(folder))
        return files;

    for (const auto& entry : fs::directory_iterator(folder))
    {
        if (!entry.is_regular_file())
            continue;

        const std::string extension = entry.path().extension().string();
        const std::string stem = entry.path().stem().string();

        if (extension == ".png" && stem.size() >= 5 &&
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
        if (sequentialMasks[i].filename() != openmpMasks[i].filename())
        {
            result.filenamesMatch = false;
            continue;
        }

        // OpenCV only decodes the PNGs; comparison is manual.
        const cv::Mat a = cv::imread(sequentialMasks[i].string(), cv::IMREAD_GRAYSCALE);
        const cv::Mat b = cv::imread(openmpMasks[i].string(), cv::IMREAD_GRAYSCALE);

        if (a.empty() || b.empty() || a.rows != b.rows || a.cols != b.cols)
        {
            result.dimensionsMatch = false;
            continue;
        }

        ++result.comparedMasks;

        for (int row = 0; row < a.rows; ++row)
        {
            const unsigned char* pa = a.ptr<unsigned char>(row);
            const unsigned char* pb = b.ptr<unsigned char>(row);

            for (int col = 0; col < a.cols; ++col)
            {
                ++result.comparedPixels;
                if (pa[col] != pb[col])
                    ++result.mismatchedPixels;
            }
        }
    }

    return result;
}

// Bit-exact comparison of two background models.
bool sameBackground(const std::vector<float>& a, const std::vector<float>& b)
{
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// =====================================================
// main
// =====================================================
int main(int argc, char* argv[])
{
    try
    {
        const Config cfg = parseArgs(argc, argv);

        omp_set_dynamic(0);

        const std::string sequentialRoot = "output/sequential";
        const std::string openmpRoot = "output/openmp_scaling";
        const std::string resultsRoot = "results";

        fs::create_directories(resultsRoot);

        const std::string performanceCsvPath =
            resultsRoot + "/openmp_thread_scaling_and_performance_analysis.csv";
        const std::string comparisonCsvPath =
            resultsRoot + "/sequential_openmp_pixel_comparison.csv";

        std::ofstream performanceCsv(performanceCsvPath, std::ios::trunc);
        std::ofstream comparisonCsv(comparisonCsvPath, std::ios::trunc);

        if (!performanceCsv || !comparisonCsv)
            throw std::runtime_error("Could not create CSV files.");

        performanceCsv
            << "Sequence,Width,Height,Frames,Threads,Max_Hardware_Threads,Repetitions,"
            << "Seq_Background_s,Seq_Compute_s,Seq_Save_s,Seq_Algorithm_s,Seq_EndToEnd_s,"
            << "OMP_Background_s,OMP_Compute_s,OMP_Save_s,OMP_Algorithm_s,OMP_EndToEnd_s,"
            << "Background_Speedup,Compute_Speedup,Algorithm_Speedup,EndToEnd_Speedup,"
            << "Algorithm_Efficiency_Percent,"
            << "Background_Identical,Expected_Masks,Generated_Masks,Pixel_Identical\n";

        comparisonCsv
            << "Sequence,Threads,Compared_Masks,Compared_Pixels,Mismatched_Pixels,"
            << "Filename_Match,Dimensions_Match,Pixel_Identical\n";

        bool allSuccessful = true;

        std::cout
            << "============================================\n"
            << " Sequential vs OpenMP\n"
            << "============================================\n"
            << "Hardware threads available: " << omp_get_num_procs() << "\n"
            << "Measured runs: " << cfg.repetitions << " (+1 warm-up)\n"
            << "Threshold: " << cfg.threshold << "\n"
            << "Background ratio: " << cfg.backgroundRatio * 100.0 << "%\n";

        for (const std::string& sequence : cfg.sequences)
        {
            std::cout << "\n--------------------------------------------\n"
                      << "Sequence: " << sequence << "\n"
                      << "--------------------------------------------\n";

            try
            {
                // Common preprocessing (not timed in the algorithm).
                const std::vector<GrayImage> frames =
                    loadImages(cfg.datasetRoot + "/" + sequence + "/input");

                const int totalFrames = static_cast<int>(frames.size());
                const int M = static_cast<int>(totalFrames * cfg.backgroundRatio);

                if (M <= 0 || M >= totalFrames)
                    throw std::runtime_error("Background ratio gives an invalid M.");

                const int expectedMasks = totalFrames - M;
                const int width = frames[0].width;
                const int height = frames[0].height;

                std::cout << "Frames: " << totalFrames << " (" << width << "x"
                          << height << "), M = " << M << "\n";

                // ------------------------------------
                // Sequential: own background + detection
                // ------------------------------------
                const std::string sequentialFolder = sequentialRoot + "/" + sequence;

                std::vector<float> sequentialBackground;
                std::vector<RunTimes> sequentialRuns;

                for (int rep = 0; rep <= cfg.repetitions; ++rep)   // rep 0 = warm-up
                {
                    const std::string folder =
                        rep == 0 ? sequentialFolder + "_warmup_temp" : sequentialFolder;

                    fs::remove_all(folder);

                    RunTimes r;

                    const auto bgStart = Clock::now();
                    sequentialBackground = calculateMeanBackground(frames, M);
                    r.background = secondsSince(bgStart);

                    const ExecutionTimes t = runSequentialBackgroundSubtraction(
                        frames, sequentialBackground, M, cfg.threshold, folder);

                    r.compute = t.computationSeconds;
                    r.saving = t.savingSeconds;
                    r.total = t.totalSeconds;

                    if (rep == 0)
                    {
                        fs::remove_all(folder);
                        continue;
                    }

                    sequentialRuns.push_back(r);

                    std::cout << "Sequential run " << rep
                              << ": bg=" << r.background
                              << "s, compute=" << r.compute
                              << "s, save=" << r.saving << "s\n";
                }

                const RunTimes seq = medianTimes(sequentialRuns);
                const double seqAlgorithm = medianOf(sequentialRuns, &RunTimes::algorithm);
                const double seqEndToEnd = medianOf(sequentialRuns, &RunTimes::endToEnd);
                const std::vector<fs::path> sequentialMasks = getMaskFiles(sequentialFolder);

                if (static_cast<int>(sequentialMasks.size()) != expectedMasks)
                    throw std::runtime_error("Sequential mask count is incorrect.");

                // Save the estimated background B as an image (not timed), so the
                // report can show input frame, background and mask side by side.
                saveImage(backgroundToImage(sequentialBackground, width, height),
                          sequentialRoot + "/" + sequence + "_background.png");

                // ------------------------------------
                // OpenMP: own background + detection
                // ------------------------------------
                for (const int threads : cfg.threadCounts)
                {
                    const std::string outputFolder =
                        openmpRoot + "/" + sequence + "/threads_" + std::to_string(threads);

                    std::vector<float> openmpBackground;
                    std::vector<RunTimes> openmpRuns;

                    for (int rep = 0; rep <= cfg.repetitions; ++rep)   // rep 0 = warm-up
                    {
                        const std::string folder =
                            rep == 0 ? outputFolder + "_warmup_temp" : outputFolder;

                        fs::remove_all(folder);

                        RunTimes r;

                        const auto bgStart = Clock::now();
                        openmpBackground = calculateMeanBackgroundOpenMP(frames, M, threads);
                        r.background = secondsSince(bgStart);

                        const ExecutionTimes t = runOpenMPPixelBackgroundSubtraction(
                            frames, openmpBackground, M, cfg.threshold, threads, folder);

                        r.compute = t.computationSeconds;
                        r.saving = t.savingSeconds;
                        r.total = t.totalSeconds;

                        if (rep == 0)
                        {
                            fs::remove_all(folder);
                            continue;
                        }

                        openmpRuns.push_back(r);

                        std::cout << "OpenMP (" << threads << "T) run " << rep
                                  << ": bg=" << r.background
                                  << "s, compute=" << r.compute
                                  << "s, save=" << r.saving << "s\n";
                    }

                    const RunTimes omp = medianTimes(openmpRuns);
                    const double ompAlgorithm = medianOf(openmpRuns, &RunTimes::algorithm);
                    const double ompEndToEnd = medianOf(openmpRuns, &RunTimes::endToEnd);

                    const bool bgIdentical = sameBackground(sequentialBackground, openmpBackground);
                    const std::vector<fs::path> openmpMasks = getMaskFiles(outputFolder);
                    const MaskComparisonResult cmp = compareMaskFolders(sequentialMasks, openmpMasks);
                    const bool identical = cmp.matches();

                    if (!bgIdentical || !identical ||
                        static_cast<int>(openmpMasks.size()) != expectedMasks)
                    {
                        allSuccessful = false;
                    }

                    const double bgSpeedup = safeDiv(seq.background, omp.background);
                    const double computeSpeedup = safeDiv(seq.compute, omp.compute);
                    const double algoSpeedup = safeDiv(seqAlgorithm, ompAlgorithm);
                    const double e2eSpeedup = safeDiv(seqEndToEnd, ompEndToEnd);
                    const double efficiency = algoSpeedup / threads * 100.0;

                    performanceCsv
                        << sequence << ',' << width << ',' << height << ','
                        << totalFrames << ',' << threads << ','
                        << omp_get_num_procs() << ',' << cfg.repetitions << ','
                        << std::setprecision(10)
                        << seq.background << ',' << seq.compute << ',' << seq.saving << ','
                        << seqAlgorithm << ',' << seqEndToEnd << ','
                        << omp.background << ',' << omp.compute << ',' << omp.saving << ','
                        << ompAlgorithm << ',' << ompEndToEnd << ','
                        << bgSpeedup << ',' << computeSpeedup << ','
                        << algoSpeedup << ',' << e2eSpeedup << ','
                        << efficiency << ','
                        << (bgIdentical ? "YES" : "NO") << ','
                        << expectedMasks << ',' << openmpMasks.size() << ','
                        << (identical ? "YES" : "NO") << '\n';

                    comparisonCsv
                        << sequence << ',' << threads << ','
                        << cmp.comparedMasks << ',' << cmp.comparedPixels << ','
                        << cmp.mismatchedPixels << ','
                        << (cmp.filenamesMatch ? "YES" : "NO") << ','
                        << (cmp.dimensionsMatch ? "YES" : "NO") << ','
                        << (identical ? "YES" : "NO") << '\n';

                    std::cout
                        << "\nOpenMP (" << threads << " threads) median:\n"
                        << "  Background speedup: " << bgSpeedup << "x\n"
                        << "  Compute speedup:    " << computeSpeedup << "x\n"
                        << "  Algorithm speedup:  " << algoSpeedup << "x"
                        << " (efficiency " << efficiency << "%)\n"
                        << "  End-to-end speedup: " << e2eSpeedup << "x\n"
                        << "  Background identical: " << (bgIdentical ? "YES" : "NO") << "\n"
                        << "  Masks identical:      " << (identical ? "YES" : "NO")
                        << " (" << cmp.mismatchedPixels << " mismatched pixels)\n";
                }
            }
            catch (const std::exception& error)
            {
                std::cerr << "ERROR in " << sequence << ": " << error.what() << '\n';
                allSuccessful = false;
            }
        }

        std::cout
            << "\n============================================\n"
            << "Performance CSV: " << performanceCsvPath << '\n'
            << "Pixel comparison CSV: " << comparisonCsvPath << '\n'
            << (allSuccessful ? "All checks passed.\n"
                              : "Some checks failed. Review the CSV files.\n")
            << "============================================\n";

        return allSuccessful ? 0 : 1;
    }
    catch (const std::exception& error)
    {
        std::cerr << "FATAL ERROR: " << error.what() << '\n';
        printUsage();
        return 1;
    }
}
