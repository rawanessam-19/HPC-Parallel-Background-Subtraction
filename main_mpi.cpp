// Sequential vs MPI experiment runner.
//
// Launch with:   mpiexec -n <P> main_mpi.exe [options]
//
// The process count is chosen by mpiexec, so one launch measures one P.
// Results are APPENDED to the CSV files, so a sweep over P is a loop of
// launches (see scripts/run_mpi_scaling.ps1).

#include "ImageIO.h"
#include "Preprocessing.h"
#include "BackgroundSubtraction.h"
#include "Evaluation.h"
#include "MPIBackgroundSubtraction.h"

#include <mpi.h>

#include <algorithm>
#include <chrono>
#include <exception>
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

namespace
{
constexpr int ROOT = 0;

// =====================================================
// Run configuration (all overridable from the command line)
// =====================================================
struct Config
{
    std::string datasetRoot = "datasets/baseline";
    std::vector<std::string> sequences =
        {"highway", "office", "pedestrians", "PETS2006"};
    int repetitions = 5;
    double backgroundRatio = 0.20;
    int threshold = 30;
};

void printUsage()
{
    std::cout
        << "Usage: mpiexec -n <P> main_mpi.exe [options]\n"
        << "  --dataset <path>        dataset root (default datasets/baseline)\n"
        << "  --sequences a,b,c       sequence folder names\n"
        << "  --reps <n>              measured repetitions (default 5)\n"
        << "  --ratio <r>             background frame ratio (default 0.20)\n"
        << "  --threshold <th>        foreground threshold (default 30)\n"
        << "Example: mpiexec -n 4 main_mpi.exe --sequences highway --reps 3\n";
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

// Every rank parses the same argv, so every rank reaches the same decision.
// Returns false if the program should exit (help or bad arguments).
bool parseArgs(int argc, char* argv[], bool isRoot, Config& cfg)
{
    try
    {
        for (int i = 1; i < argc; ++i)
        {
            const std::string arg = argv[i];

            if (arg == "--help" || arg == "-h")
            {
                if (isRoot)
                    printUsage();
                return false;
            }

            if (i + 1 >= argc)
                throw std::runtime_error("Missing value for " + arg);

            const std::string value = argv[++i];

            if (arg == "--dataset")
                cfg.datasetRoot = value;
            else if (arg == "--sequences")
                cfg.sequences = splitCsv(value);
            else if (arg == "--reps")
                cfg.repetitions = std::stoi(value);
            else if (arg == "--ratio")
                cfg.backgroundRatio = std::stod(value);
            else if (arg == "--threshold")
                cfg.threshold = std::stoi(value);
            else
                throw std::runtime_error("Unknown option: " + arg);
        }

        if (cfg.sequences.empty())
            throw std::runtime_error("Need at least one sequence.");

        if (cfg.repetitions <= 0)
            throw std::runtime_error("--reps must be positive.");

        if (cfg.backgroundRatio <= 0.0 || cfg.backgroundRatio >= 1.0)
            throw std::runtime_error("--ratio must be between 0 and 1.");

        return true;
    }
    catch (const std::exception& error)
    {
        if (isRoot)
        {
            std::cerr << "ERROR: " << error.what() << '\n';
            printUsage();
        }
        return false;
    }
}

// =====================================================
// Timing helpers
// =====================================================
double median(std::vector<double> values)
{
    if (values.empty())
        return 0.0;

    std::sort(values.begin(), values.end());

    const std::size_t middle = values.size() / 2;

    if (values.size() % 2 == 1)
        return values[middle];

    return (values[middle - 1] + values[middle]) / 2.0;
}

double safeDiv(double a, double b)
{
    return b > 0.0 ? a / b : 0.0;
}

double secondsSince(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Slowest rank's value, delivered to the root (local value elsewhere).
double maxOverRanks(double value, MPI_Comm comm)
{
    double result = value;
    MPI_Reduce(&value, &result, 1, MPI_DOUBLE, MPI_MAX, ROOT, comm);
    return result;
}

// Sequential timings (same definitions as main.cpp).
struct SequentialTimes
{
    double background = 0.0;
    double compute = 0.0;
    double saving = 0.0;
    double total = 0.0;   // detection + saving

    double algorithm() const { return background + compute; }
    double endToEnd() const { return background + total; }
};

// MPI timings, as seen by the root after the per-rank values are reduced.
struct MPITimes
{
    double backgroundWall = 0.0;      // whole background stage, incl. scatter
    double backgroundCompute = 0.0;   // max over ranks, pixel work only
    double backgroundComm = 0.0;      // root time in Scatterv
    double compute = 0.0;             // detection: max over ranks, pixel work only
    double comm = 0.0;                // detection: root time inside Scatterv/Gatherv
                                      // (data transfer + waiting for other ranks)
    double saving = 0.0;              // root writing masks
    double total = 0.0;               // detection + communication + saving (wall)
    double detectionWall = 0.0;       // detection + communication, excl. saving (wall)

    // Pure parallel work, communication excluded (diagnostic only).
    double algorithmComputeOnly() const { return backgroundCompute + compute; }

    // Background stage + detection incl. communication, excl. saving.
    // Both parts are wall-clock times, so waiting is counted exactly once.
    double algorithmWithComm() const { return backgroundWall + detectionWall; }

    double endToEnd() const { return backgroundWall + total; }
};

template <typename T, typename F>
double medianOf(const std::vector<T>& runs, F field)
{
    std::vector<double> values;
    for (const T& run : runs)
        values.push_back(field(run));
    return median(values);
}

bool fileIsEmptyOrMissing(const std::string& path)
{
    return !fs::exists(path) || fs::file_size(path) == 0;
}

// =====================================================
// Experiment for one sequence (called on every rank)
// =====================================================
bool runSequence(
    const Config& cfg,
    const std::string& sequence,
    int processCount,
    MPI_Comm comm,
    std::ofstream& performanceCsv,
    std::ofstream& comparisonCsv)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const bool isRoot = rank == ROOT;

    // ------------------------------------
    // Common preprocessing: only the root reads the dataset.
    // A loading error must not leave the other ranks waiting,
    // so the root broadcasts a status together with the metadata.
    // ------------------------------------
    std::vector<GrayImage> frames;
    int meta[5] = {0, 0, 0, 0, 0};   // ok, width, height, totalFrames, M

    if (isRoot)
    {
        std::cout << "\n--------------------------------------------\n"
                  << "Sequence: " << sequence << "\n"
                  << "--------------------------------------------\n";

        try
        {
            frames = loadImages(cfg.datasetRoot + "/" + sequence + "/input");

            const int totalFrames = static_cast<int>(frames.size());
            const int M = static_cast<int>(totalFrames * cfg.backgroundRatio);

            if (M <= 0 || M >= totalFrames)
                throw std::runtime_error("Background ratio gives an invalid M.");

            meta[0] = 1;
            meta[1] = frames[0].width;
            meta[2] = frames[0].height;
            meta[3] = totalFrames;
            meta[4] = M;

            std::cout << "Frames: " << totalFrames << " (" << meta[1] << "x"
                      << meta[2] << "), M = " << M
                      << ", processes = " << processCount << "\n";
        }
        catch (const std::exception& error)
        {
            std::cerr << "ERROR in " << sequence << ": " << error.what() << '\n';
            frames.clear();
        }
    }

    MPI_Bcast(meta, 5, MPI_INT, ROOT, comm);

    if (meta[0] == 0)
        return false;

    const int width = meta[1];
    const int height = meta[2];
    const int totalFrames = meta[3];
    const int M = meta[4];
    const int expectedMasks = totalFrames - M;

    // ------------------------------------
    // Sequential baseline (root only), measured in the same run.
    // The other ranks wait at the barrier.
    // ------------------------------------
    const std::string sequentialFolder = "output/sequential/" + sequence;

    std::vector<float> sequentialBackground;
    std::vector<SequentialTimes> sequentialRuns;

    if (isRoot)
    {
        for (int rep = 0; rep <= cfg.repetitions; ++rep)   // rep 0 = warm-up
        {
            const std::string folder =
                rep == 0 ? sequentialFolder + "_warmup_temp" : sequentialFolder;

            fs::remove_all(folder);

            SequentialTimes r;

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
    }

    MPI_Barrier(comm);

    // ------------------------------------
    // MPI: own (distributed) background + detection
    // ------------------------------------
    const RowPartition partition = makeRowPartition(width, height, comm);

    if (isRoot)
    {
        // Extra rows go to the first ranks, so back() is the smallest share.
        std::cout << "Rows per process: " << partition.pixelCounts.back() / width
                  << "-" << partition.pixelCounts.front() / width << "\n";
    }

    const std::string mpiFolder =
        "output/mpi/" + sequence + "/procs_" + std::to_string(processCount);

    std::vector<float> localBackground;
    std::vector<MPITimes> mpiRuns;

    for (int rep = 0; rep <= cfg.repetitions; ++rep)   // rep 0 = warm-up
    {
        const std::string folder =
            rep == 0 ? mpiFolder + "_warmup_temp" : mpiFolder;

        if (isRoot)
            fs::remove_all(folder);

        // Start every rank together.
        MPI_Barrier(comm);

        // Background stage. The closing barrier makes the wall time
        // cover the slowest rank, not just the root.
        MPIRankTimes bg;
        const double bgStart = MPI_Wtime();
        localBackground = calculateMeanBackgroundMPI(frames, M, partition, comm, bg);
        MPI_Barrier(comm);
        const double bgWall = MPI_Wtime() - bgStart;

        // Detection stage. It ends when the root has saved the last mask.
        const MPIRankTimes det = runMPIBackgroundSubtraction(
            frames, localBackground, M, totalFrames, cfg.threshold,
            partition, folder, comm);

        // Reduce per-rank times outside the timed regions.
        MPITimes r;
        r.backgroundWall = bgWall;
        r.backgroundCompute = maxOverRanks(bg.computationSeconds, comm);
        r.backgroundComm = bg.communicationSeconds;
        r.compute = maxOverRanks(det.computationSeconds, comm);
        r.comm = det.communicationSeconds;
        r.saving = det.savingSeconds;
        r.total = det.totalSeconds;
        // Rank 0 finishes last (it saves after each Gatherv), and all ranks
        // started together after the barrier, so this is the stage's wall time.
        r.detectionWall = det.totalSeconds - det.savingSeconds;

        if (rep == 0)
        {
            if (isRoot)
                fs::remove_all(folder);
            continue;
        }

        mpiRuns.push_back(r);

        if (isRoot)
        {
            std::cout << "MPI (" << processCount << "P) run " << rep
                      << ": bg=" << r.backgroundWall
                      << "s, compute=" << r.compute
                      << "s, comm=" << r.comm
                      << "s, save=" << r.saving << "s\n";
        }
    }

    // Collect the distributed background for verification.
    const std::vector<float> mpiBackground =
        gatherBackgroundMPI(localBackground, partition, comm);

    if (!isRoot)
        return true;

    // ------------------------------------
    // Verification and results (root only)
    // ------------------------------------
    SequentialTimes seq;
    seq.background = medianOf(sequentialRuns, [](const SequentialTimes& t) { return t.background; });
    seq.compute = medianOf(sequentialRuns, [](const SequentialTimes& t) { return t.compute; });
    seq.saving = medianOf(sequentialRuns, [](const SequentialTimes& t) { return t.saving; });
    seq.total = medianOf(sequentialRuns, [](const SequentialTimes& t) { return t.total; });

    MPITimes mpi;
    mpi.backgroundWall = medianOf(mpiRuns, [](const MPITimes& t) { return t.backgroundWall; });
    mpi.backgroundCompute = medianOf(mpiRuns, [](const MPITimes& t) { return t.backgroundCompute; });
    mpi.backgroundComm = medianOf(mpiRuns, [](const MPITimes& t) { return t.backgroundComm; });
    mpi.compute = medianOf(mpiRuns, [](const MPITimes& t) { return t.compute; });
    mpi.comm = medianOf(mpiRuns, [](const MPITimes& t) { return t.comm; });
    mpi.saving = medianOf(mpiRuns, [](const MPITimes& t) { return t.saving; });
    mpi.total = medianOf(mpiRuns, [](const MPITimes& t) { return t.total; });

    // Totals: median of the per-run totals (not the sum of medians).
    const double seqAlgorithm = medianOf(sequentialRuns, [](const SequentialTimes& t) { return t.algorithm(); });
    const double seqEndToEnd = medianOf(sequentialRuns, [](const SequentialTimes& t) { return t.endToEnd(); });
    const double mpiComputeOnly = medianOf(mpiRuns, [](const MPITimes& t) { return t.algorithmComputeOnly(); });
    const double mpiWithComm = medianOf(mpiRuns, [](const MPITimes& t) { return t.algorithmWithComm(); });
    const double mpiEndToEnd = medianOf(mpiRuns, [](const MPITimes& t) { return t.endToEnd(); });

    const bool bgIdentical = backgroundsIdentical(sequentialBackground, mpiBackground);
    const std::size_t sequentialMaskCount = listMaskFiles(sequentialFolder).size();
    const std::size_t mpiMaskCount = listMaskFiles(mpiFolder).size();
    const MaskComparison cmp = compareMaskFolders(sequentialFolder, mpiFolder);
    const bool identical = cmp.matches();

    const bool success =
        bgIdentical && identical &&
        static_cast<int>(sequentialMaskCount) == expectedMasks &&
        static_cast<int>(mpiMaskCount) == expectedMasks;

    const double computeSpeedup = safeDiv(seqAlgorithm, mpiComputeOnly);
    const double withCommSpeedup = safeDiv(seqAlgorithm, mpiWithComm);
    const double e2eSpeedup = safeDiv(seqEndToEnd, mpiEndToEnd);
    const double computeEfficiency = computeSpeedup / processCount * 100.0;
    const double withCommEfficiency = withCommSpeedup / processCount * 100.0;

    performanceCsv
        << sequence << ',' << width << ',' << height << ','
        << totalFrames << ',' << processCount << ',' << cfg.repetitions << ','
        << std::setprecision(10)
        << seq.background << ',' << seq.compute << ',' << seq.saving << ','
        << seqAlgorithm << ',' << seqEndToEnd << ','
        << mpi.backgroundWall << ',' << mpi.backgroundCompute << ','
        << mpi.backgroundComm << ','
        << mpi.compute << ',' << mpi.comm << ',' << mpi.saving << ','
        << mpiComputeOnly << ',' << mpiWithComm << ','
        << mpiEndToEnd << ','
        << computeSpeedup << ',' << withCommSpeedup << ',' << e2eSpeedup << ','
        << computeEfficiency << ',' << withCommEfficiency << ','
        << (bgIdentical ? "YES" : "NO") << ','
        << expectedMasks << ',' << mpiMaskCount << ','
        << (identical ? "YES" : "NO") << '\n';

    comparisonCsv
        << sequence << ',' << processCount << ','
        << cmp.comparedMasks << ',' << cmp.comparedPixels << ','
        << cmp.mismatchedPixels << ','
        << (cmp.filenamesMatch ? "YES" : "NO") << ','
        << (cmp.dimensionsMatch ? "YES" : "NO") << ','
        << (identical ? "YES" : "NO") << '\n';

    performanceCsv.flush();
    comparisonCsv.flush();

    std::cout
        << "\nMPI (" << processCount << " processes) median:\n"
        << "  Algorithm speedup, compute only:   " << computeSpeedup << "x"
        << " (efficiency " << computeEfficiency << "%)\n"
        << "  Algorithm speedup, incl. comm:     " << withCommSpeedup << "x"
        << " (efficiency " << withCommEfficiency << "%)\n"
        << "  End-to-end speedup:                " << e2eSpeedup << "x\n"
        << "  Background identical: " << (bgIdentical ? "YES" : "NO") << "\n"
        << "  Masks identical:      " << (identical ? "YES" : "NO")
        << " (" << cmp.mismatchedPixels << " mismatched pixels)\n";

    return success;
}
}   // namespace


// =====================================================
// main
// =====================================================
int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    const MPI_Comm comm = MPI_COMM_WORLD;

    int rank = 0;
    int processCount = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &processCount);

    const bool isRoot = rank == ROOT;

    Config cfg;

    if (!parseArgs(argc, argv, isRoot, cfg))
    {
        MPI_Finalize();
        return 0;
    }

    try
    {
        const std::string resultsRoot = "results";
        const std::string performanceCsvPath =
            resultsRoot + "/mpi_process_scaling_and_performance_analysis.csv";
        const std::string comparisonCsvPath =
            resultsRoot + "/sequential_mpi_pixel_comparison.csv";

        std::ofstream performanceCsv;
        std::ofstream comparisonCsv;

        // Only the root writes files. CSVs are appended, so one sweep over
        // process counts collects all rows in the same file.
        if (isRoot)
        {
            fs::create_directories(resultsRoot);

            const bool newPerformance = fileIsEmptyOrMissing(performanceCsvPath);
            const bool newComparison = fileIsEmptyOrMissing(comparisonCsvPath);

            performanceCsv.open(performanceCsvPath, std::ios::app);
            comparisonCsv.open(comparisonCsvPath, std::ios::app);

            if (!performanceCsv || !comparisonCsv)
                throw std::runtime_error("Could not open CSV files.");

            if (newPerformance)
            {
                performanceCsv
                    << "Sequence,Width,Height,Frames,Processes,Repetitions,"
                    << "Seq_Background_s,Seq_Compute_s,Seq_Save_s,Seq_Algorithm_s,Seq_EndToEnd_s,"
                    << "MPI_Background_s,MPI_Background_Compute_s,MPI_Background_Comm_s,"
                    << "MPI_Compute_s,MPI_Comm_s,MPI_Save_s,"
                    << "MPI_Algorithm_ComputeOnly_s,MPI_Algorithm_WithComm_s,MPI_EndToEnd_s,"
                    << "ComputeOnly_Speedup,WithComm_Speedup,EndToEnd_Speedup,"
                    << "ComputeOnly_Efficiency_Percent,WithComm_Efficiency_Percent,"
                    << "Background_Identical,Expected_Masks,Generated_Masks,Pixel_Identical\n";
            }

            if (newComparison)
            {
                comparisonCsv
                    << "Sequence,Processes,Compared_Masks,Compared_Pixels,Mismatched_Pixels,"
                    << "Filename_Match,Dimensions_Match,Pixel_Identical\n";
            }

            std::cout
                << "============================================\n"
                << " Sequential vs MPI\n"
                << "============================================\n"
                << "Processes: " << processCount << "\n"
                << "Measured runs: " << cfg.repetitions << " (+1 warm-up)\n"
                << "Threshold: " << cfg.threshold << "\n"
                << "Background ratio: " << cfg.backgroundRatio * 100.0 << "%\n";
        }

        bool allSuccessful = true;

        for (const std::string& sequence : cfg.sequences)
        {
            if (!runSequence(cfg, sequence, processCount, comm,
                             performanceCsv, comparisonCsv))
            {
                allSuccessful = false;
            }
        }

        if (isRoot)
        {
            std::cout
                << "\n============================================\n"
                << "Performance CSV: " << performanceCsvPath << '\n'
                << "Pixel comparison CSV: " << comparisonCsvPath << '\n'
                << (allSuccessful ? "All checks passed.\n"
                                  : "Some checks failed. Review the CSV files.\n")
                << "============================================\n";
        }

        MPI_Finalize();
        return (isRoot && !allSuccessful) ? 1 : 0;
    }
    catch (const std::exception& error)
    {
        // An error on one rank would leave the others blocked inside a
        // collective call, so stop the whole job.
        std::cerr << "FATAL ERROR (rank " << rank << "): " << error.what() << '\n';
        MPI_Abort(comm, 1);
        return 1;
    }
}
