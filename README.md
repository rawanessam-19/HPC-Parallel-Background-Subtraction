
# Parallel Background Subtraction

## 1. Project Overview

This project implements a **Background Subtraction System** using C++ and compares three processing approaches:

1. **Sequential:** Single-threaded processing.
2. **OpenMP:** Shared-memory parallel processing.
3. **MPI:** Distributed-memory parallel processing.

The objective is to detect moving foreground objects in video sequences and compare the correctness and performance of the three implementations.

The project uses a **Mean-Based Background Model** and the CDnet 2014 dataset.

---

## 2. Background Subtraction Method

The project uses a Mean-Based Background Model consisting of two main stages.

### 2.1 Background Estimation

The background is estimated by averaging the first `M` input frames, pixel by pixel:

```text
B(x,y) = (I_1(x,y) + I_2(x,y) + ... + I_M(x,y)) / M
```

Where:
- `B(x,y)`: Estimated background intensity at pixel `(x,y)`.
- `I_i(x,y)`: Pixel intensity at position `(x,y)` in frame `i`.
- `M`: Number of initial frames used to build the background model.

For the current Sequential baseline experiments, the first **20% of each sequence** is used independently to estimate its mean background. The remaining 80% is used for foreground detection.

### 2.2 Foreground Detection

For each frame in the detection portion, calculate the absolute difference between the current frame and the estimated background:

```text
D(x,y) = ABS(I_current(x,y) - B(x,y))
```

Apply the threshold:

```text
Foreground(x,y) = 255, if D(x,y) > TH
Foreground(x,y) = 0,   otherwise
```

Where:
- `TH`: Foreground detection threshold.
- `255`: Foreground pixel.
- `0`: Background pixel.

The current Sequential implementation uses `TH = 30`.

The result is a binary foreground mask for each processed frame.

---

## 3. Dataset

The project uses the **CDnet 2014 (ChangeDetection.net) Dataset**.

The experiments use the **Baseline** category (sequences with comparatively stable background conditions). The **Dynamic Background** category is listed below for reference but was not used in the final experiments, because a single mean background cannot model moving water or leaves.

### 3.1 Selected Sequences

```text
datasets/
├── baseline/
│   ├── highway/
│   │   ├── input/
│   │   └── groundtruth/
│   ├── office/
│   │   ├── input/
│   │   └── groundtruth/
│   ├── pedestrians/
│   │   ├── input/
│   │   └── groundtruth/
│   └── PETS2006/
│       ├── input/
│       └── groundtruth/
└── dynamicBackground/
    ├── boats/
    ├── canoe/
    ├── fall/
    ├── fountain01/
    ├── fountain02/
    └── overpass/
```

Each sequence contains:

- **`input/`**: Original video frames used by the algorithm.
- **`groundtruth/`**: Reference foreground masks used only to evaluate the generated results.

> **Important:** Groundtruth images must not be used for background estimation or foreground detection. They are reserved for evaluation.

### 3.2 Development and Testing Sequences

All three implementations (Sequential, OpenMP and MPI) are complete and verified on the four selected **Baseline** sequences:

1. **Highway**
2. **Office**
3. **Pedestrians**
4. **PETS2006**

In addition, the first 600 frames of Highway were resized to 320×240, 640×480, 1280×720 and 1920×1080 to measure how performance changes with the input size (see Section 11.4). The resized frames are used for timing only.

### 3.3 Background Initialization Per Sequence

Each sequence has its own background model because each sequence represents a different camera view and environment.

The first 20% of each sequence's frames (`--ratio 0.20`) are used to calculate its mean background. The background is calculated once per sequence, kept in memory, and reused for all of its foreground detection frames.

---

## 4. Technologies

| Technology | Purpose |
|---|---|
| C++ | Programming language |
| MSYS2 g++ (UCRT64) or MSVC | C++17 compiler |
| CMake | Build system (optional, see `CMakeLists.txt`) |
| OpenCV | Image reading and writing |
| OpenMP | Shared-memory parallelism |
| MS-MPI | Distributed-memory parallelism (MPI) |
| Visual Studio Code | Development environment (optional) |

**OpenCV is used only for image reading and writing.** Background estimation, foreground detection, and parallel processing calculations are implemented manually using standard C++ data structures and operations.

---

## 5. Project Structure

```text
HPC-Parallel-Background-Subtraction/
│
├── datasets/                 # CDnet 2014 data (not in git)
│   └── baseline/
│
├── include/
│   ├── BackgroundSubtraction.h
│   ├── Evaluation.h
│   ├── ImageIO.h
│   ├── MPIBackgroundSubtraction.h
│   ├── OpenMP.h
│   └── Preprocessing.h
│
├── src/
│   ├── common/
│   │   ├── Evaluation.cpp     # mask / background comparison
│   │   ├── ImageIO.cpp        # OpenCV image I/O only
│   │   └── Preprocessing.cpp  # sequential mean background
│   ├── sequential/
│   │   └── Sequential.cpp
│   ├── openmp/
│   │   └── OpenMP.cpp
│   └── mpi/
│       └── MPI.cpp
│
├── scripts/
│   └── run_mpi_scaling.ps1    # sweep main_mpi.exe over process counts
│
├── results/                   # timing and pixel-comparison CSV files
├── output/                    # generated masks (not in git)
│
├── main.cpp                   # Sequential vs OpenMP experiments
├── main_mpi.cpp               # Sequential vs MPI experiments
├── CMakeLists.txt
└── README.md
```

The Sequential, OpenMP and MPI implementations are complete for all four selected Baseline sequences.

---

## 6. Requirements

Before building the project, install:

- Windows 10 or 11.
- Visual Studio Build Tools with the MSVC C++ compiler.
- OpenCV 5.x (64-bit), or a compatible OpenCV build.
- MS-MPI SDK and runtime for the MPI implementation.
- Visual Studio Code (optional).

**Note:** Use an x64 compiler and matching x64 OpenCV libraries.

---

## 7. Configuration

Set the following environment variables according to the local installation directories:

| Environment Variable | Description |
|---|---|
| `OPENCV_DIR` | Root directory of the OpenCV installation |
| `MSMPI_DIR` | MS-MPI installation directory |

The `OPENCV_DIR` directory should contain the OpenCV `build` folder.

---

## 8. Build and Run the Sequential and OpenMP Implementation

`main.exe` runs the Sequential baseline and the OpenMP version for each selected sequence:

1. Loads the sequence frames as grayscale images (not timed).
2. Uses the first 20% of frames to calculate the mean background.
3. Processes the remaining 80% of frames using absolute pixel difference and the threshold (`TH = 30`), and saves one foreground mask per detection frame.
4. Repeats steps 2–3 with OpenMP for every requested thread count (1 warm-up + N measured runs, median reported).
5. Verifies that the OpenMP background is bit-identical and every mask is pixel-identical to the Sequential output, and writes the timing and comparison CSV files.

**Build with CMake (any compiler):**

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
.\build\main.exe --help
```

This builds `main.exe`, and `main_mpi.exe` when MPI is found. The manual commands below do the same.

OpenCV is restricted to image input/output in `src/common/ImageIO.cpp`. The image calculations use standard C++ data structures and operations.

### 8.1 Open an MSVC Terminal

Open **Developer PowerShell for Visual Studio** or **Developer Command Prompt for Visual Studio** for an x64 build.

Alternatively, initialize MSVC from PowerShell using:

```powershell
cmd /k """C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"" && powershell"
```

### 8.2 Add the OpenCV Runtime DLL Directory

In PowerShell, run:

```powershell
$env:Path = "$env:OPENCV_DIR\build\x64\vc16\bin;$env:Path"
```

### 8.3 Compile

`main.cpp` includes the OpenMP code, so it must be compiled with OpenMP enabled. Use the command in Section 8.4 (MSVC) or 8.5 (MSYS2 g++).

### 8.4 Build with OpenMP (MSVC)

The current `main.cpp` runs both the Sequential baseline and the OpenMP experiments. Add the OpenMP source, `/O2` and `/openmp`:

```powershell
cl /std:c++17 /EHsc /O2 /openmp /I"include" /I"$env:OPENCV_DIR\build\include" main.cpp src\common\ImageIO.cpp src\common\Preprocessing.cpp src\sequential\Sequential.cpp src\openmp\OpenMP.cpp /link /LIBPATH:"$env:OPENCV_DIR\build\x64\vc16\lib" opencv_world510.lib
```

**Always build with optimization (`/O2`).** Unoptimized builds make the timing results meaningless.

### 8.5 Alternative Build with MSYS2 g++ (UCRT64)

If MSVC is not available, MSYS2 g++ with the MSYS2 OpenCV package can be used:

```bat
C:\msys64\usr\bin\bash -lc "pacman -S --needed --noconfirm mingw-w64-ucrt-x86_64-opencv"

g++ -std=c++17 -O2 -fopenmp -Iinclude -IC:/msys64/ucrt64/include/opencv5 main.cpp src/common/ImageIO.cpp src/common/Preprocessing.cpp src/sequential/Sequential.cpp src/openmp/OpenMP.cpp -lopencv_imgcodecs -lopencv_core -o main.exe
```

`C:\msys64\ucrt64\bin` must be on `PATH` at run time so the OpenCV DLLs are found. Use the `opencv4` include folder instead if an OpenCV 4.x package is installed.

### 8.6 Run

```powershell
.\main.exe                                   # all defaults
.\main.exe --help                            # list options
.\main.exe --sequences highway --threads 1,2,4,8 --reps 3
.\main.exe --threads 1,2,4,8,12,16 --reps 5
```

| Option | Default | Meaning |
|---|---|---|
| `--dataset <path>` | `datasets/baseline` | Dataset root |
| `--sequences a,b,c` | `highway,office,pedestrians,PETS2006` | Sequences to run |
| `--threads 1,2,4,8` | `1,2,4,8` | OpenMP thread counts to test |
| `--reps <n>` | `5` | Measured repetitions (plus one warm-up) |
| `--ratio <r>` | `0.20` | Fraction of frames used for the background |
| `--threshold <th>` | `30` | Foreground threshold |

The current program runs the four configured Baseline sequences:

- Highway
- Office
- Pedestrians
- PETS2006

For each sequence, the initialization size is calculated as 20% of that sequence's frame count. The foreground threshold is `TH = 30`.

Outputs are saved under:

```text
output/sequential/<sequence>/                      # Sequential masks
output/openmp_scaling/<sequence>/threads_<n>/      # OpenMP masks
results/openmp_thread_scaling_and_performance_analysis.csv
results/sequential_openmp_pixel_comparison.csv
```

Run the program from the project root so that relative paths resolve correctly.

---

## 9. Implementation Approaches

### 9.1 Sequential

The Sequential implementation processes each sequence using one thread and serves as the correctness and performance baseline.

It is implemented and tested on Highway, Office, Pedestrians, and PETS2006.

### 9.2 OpenMP

The OpenMP implementation (`src/openmp/OpenMP.cpp`) independently performs both stages with a configurable thread count:

- **Background estimation** (`calculateMeanBackgroundOpenMP`): the image is split into blocks of 8 rows. Each thread owns whole blocks, so no two threads write the same background pixel (no races, atomics, or reductions). Inside a block, frames are accumulated in the same order as the Sequential version, so the background is bit-identical.
- **Foreground detection** (`runOpenMPPixelBackgroundSubtraction`): frames are processed in batches of 64. The work unit is one (frame, row) pair. The index is decoded once per row, and the inner pixel loop is contiguous, so it can be vectorized. Each thread writes only its own output rows.
- **Mask saving**: masks in a batch are written to disk in parallel (`schedule(dynamic, 1)`). Exceptions are collected per mask and rethrown outside the parallel region.

The arithmetic is identical to the Sequential version, so the masks are pixel-identical.

### 9.3 MPI

The MPI implementation (`src/mpi/MPI.cpp`, header `include/MPIBackgroundSubtraction.h`) is a separate program, `main_mpi.cpp`, because the process count is set by `mpiexec -n P`.

- **Input**: only rank 0 reads the dataset. It broadcasts the width, height, frame count and `M` to the other ranks. If loading fails, it broadcasts an error flag so every rank skips that sequence.
- **Partition** (`makeRowPartition`): image rows are split as evenly as possible. The first `height % P` ranks get one extra row, so uneven splits work. If `P` is larger than the number of rows, the extra ranks get 0 rows. The per-rank pixel counts and offsets are passed directly to `MPI_Scatterv`/`MPI_Gatherv`.
- **Background estimation** (`calculateMeanBackgroundMPI`): for each of the first `M` frames, rank 0 scatters the rows and each rank adds them to its own slice of the background. Frames are added in the same order as the Sequential version, so the background is bit-identical. The background stays distributed: each rank keeps only its rows.
- **Foreground detection** (`runMPIBackgroundSubtraction`): for each detection frame, rank 0 scatters the rows, each rank thresholds them against its local background slice, and rank 0 gathers the mask rows (`MPI_Gatherv`) and saves the complete mask.
- **Verification**: rank 0 also runs the Sequential version in the same launch. It gathers the MPI background to compare it bit for bit, and compares every mask with the Sequential mask pixel by pixel (`src/common/Evaluation.cpp`).
- **Errors**: an exception after the first collective call ends the whole job with `MPI_Abort`, so no rank is left waiting.

The arithmetic is identical to the Sequential version, so the masks are pixel-identical.

**MPI timing columns** (median of the measured runs):

| Column | Meaning |
|---|---|
| `MPI_Background_s` | Wall time of the whole background stage, including scatters (closed by a barrier) |
| `MPI_Background_Compute_s`, `MPI_Compute_s` | Pixel work only; slowest rank (`MPI_MAX`) |
| `MPI_Background_Comm_s`, `MPI_Comm_s` | Rank 0's time inside `Scatterv`/`Gatherv` (includes waiting for slower ranks) |
| `MPI_Save_s` | Rank 0 writing masks |
| `MPI_Algorithm_ComputeOnly_s` | Background compute + detection compute (**communication excluded**) |
| `MPI_Algorithm_WithComm_s` | Background stage + detection compute + communication (**communication included**, saving excluded) |
| `MPI_EndToEnd_s` | Background stage + detection, communication and saving (image loading excluded) |

All three approaches use the same background model, detection threshold, and test frames to ensure a fair comparison.

### 9.4 Build and Run the MPI Implementation

MS-MPI is required: install both the runtime (`mpiexec`) and the SDK (headers and libraries).

**MSVC** (the MS-MPI SDK sets `MSMPI_INC` and `MSMPI_LIB64`):

```powershell
cl /std:c++17 /EHsc /O2 /I"include" /I"$env:MSMPI_INC" /I"$env:OPENCV_DIR\build\include" main_mpi.cpp src\common\ImageIO.cpp src\common\Preprocessing.cpp src\common\Evaluation.cpp src\sequential\Sequential.cpp src\mpi\MPI.cpp /link /LIBPATH:"$env:MSMPI_LIB64" /LIBPATH:"$env:OPENCV_DIR\build\x64\vc16\lib" msmpi.lib opencv_world510.lib /OUT:main_mpi.exe
```

**MSYS2 g++ (UCRT64)** (install with `pacman -S mingw-w64-ucrt-x86_64-msmpi`):

```bat
g++ -std=c++17 -O2 -Iinclude -IC:/msys64/ucrt64/include/opencv5 main_mpi.cpp src/common/ImageIO.cpp src/common/Preprocessing.cpp src/common/Evaluation.cpp src/sequential/Sequential.cpp src/mpi/MPI.cpp -lmsmpi -lopencv_imgcodecs -lopencv_core -o main_mpi.exe
```

**Run** from the project root:

```powershell
mpiexec -n 4 .\main_mpi.exe                                  # all defaults
mpiexec -n 3 .\main_mpi.exe --sequences highway --reps 3     # uneven split (240 rows / 3)
.\scripts\run_mpi_scaling.ps1 -Processes 1,2,3,4,8           # sweep over process counts
```

Options: `--dataset`, `--sequences`, `--reps`, `--ratio`, `--threshold` (same meaning as in `main.exe`).

Outputs:

```text
output/mpi/<sequence>/procs_<P>/                         # MPI masks
results/mpi_process_scaling_and_performance_analysis.csv  # appended per launch
results/sequential_mpi_pixel_comparison.csv               # appended per launch
```

The CSV files are **appended**, so a sweep over process counts collects all rows in one file. `run_mpi_scaling.ps1` deletes the old files first, unless you pass `-KeepOldResults`.

---

## 10. Performance Evaluation

The implementations are compared using:

- **Execution Time**
- **Speedup**
- **Parallel Efficiency**

### 10.1 Speedup

```text
Speedup(p) = Sequential_Time / Parallel_Time(p)
```

### 10.2 Parallel Efficiency

```text
Efficiency(p) = Speedup(p) / p
```

Where `p` is the number of OpenMP threads or MPI processes.

Efficiency may be reported as a percentage by multiplying the result by `100`.

### 10.3 Detection Accuracy

Correctness of the parallel versions is verified by comparing them with the Sequential output (bit-identical background, pixel-identical masks). Detection quality against the CDnet groundtruth (Precision, Recall, F1-score) was not measured in this version and is left as future work.

Groundtruth is used only for evaluation, not as an input to the background subtraction algorithm.

---

## 11. Results

### 11.1 Sequential Baseline Results

The multi-sequence Sequential program was compiled successfully with MSVC and executed successfully on all four selected CDnet 2014 Baseline sequences.

| Sequence | Total frames | Background frames (20%) | Detection frames / masks | Dimensions | Execution time (seconds) |
|---|---:|---:|---:|---:|---:|
| Highway | 1,700 | 340 | 1,360 | 320 × 240 | 6.3989 |
| Office | 2,050 | 410 | 1,640 | 360 × 240 | 6.0703 |
| Pedestrians | 1,099 | 219 | 880 | 360 × 240 | 3.8386 |
| PETS2006 | 1,200 | 240 | 960 | 720 × 576 | 8.3472 |
| **Total** | **6,049** | **1,209** | **4,840** | — | **24.6549*** |

*The total execution time shown is the sum of the four reported per-sequence times, not a separately measured end-to-end runtime.*

The program verified that the generated mask count matched the expected number of detection frames for every sequence. Beginning, middle, and end masks were visually inspected for all four sequences.

**Timing note:** These first Sequential times cover foreground detection and mask saving, and exclude image loading and background calculation. The OpenMP and MPI comparisons below use the "algorithm time" (background + detection) measured in the same run.

### 11.2 OpenMP Results

**Test machine:** Intel Core i7-11800H (8 physical cores, 16 logical threads), Windows, MSYS2 g++ 16.2 `-O2 -fopenmp`, OpenCV 5.1.
**Method:** each configuration has 1 warm-up run and 5 measured runs, and the median is reported. Each version computes its own background. The speedups below are against the Sequential version in the same run.

**Algorithm speedup** (background estimation + foreground detection; excludes image loading and mask saving):

| Threads | Highway | Office | Pedestrians | PETS2006 |
|---:|---:|---:|---:|---:|
| 1 | 1.02× | 1.03× | 1.02× | 1.05× |
| 2 | 2.03× | 2.05× | 2.00× | 2.10× |
| 4 | 3.78× | 3.87× | 3.83× | 3.89× |
| 8 | 4.19× | 4.20× | 4.13× | 4.65× |
| 12 | 5.85× | 5.96× | 5.54× | 4.96× |
| 16 | 4.81× | 5.03× | 5.70× | 4.70× |

**End-to-end speedup** (including mask saving) reaches 4.4× (Highway), 4.9× (Office), 3.7× (Pedestrians), and 5.4× (PETS2006).

**Correctness:** for every sequence and thread count, the OpenMP background is bit-identical to Sequential, and all masks match pixel by pixel (0 mismatched pixels).

**Observations:**
- Scaling is near-linear up to 4 threads (94–97% efficiency).
- Above 8 threads the speedup saturates at about 5–6×. The per-pixel work is one subtraction and one comparison, so the kernel is limited by memory bandwidth, not by computation.
- 16 threads is slower than 12. The CPU has 8 physical cores, so beyond 8 threads, hyper-threads share a core's resources, and the OS also needs CPU time.
- The compute times are short (about 0.01–0.35 s), so small run-to-run variation is visible. Larger input sizes are tested in Section 11.4.

### 11.3 MPI Results

Same machine and method (1 warm-up + 5 measured runs, median). Speedup against the Sequential version measured in the same launch.

| Processes | Compute-only speedup (range over the 4 sequences) | Speedup including communication |
|---:|---:|---:|
| 1 | 1.15–1.21× | 0.96–1.03× |
| 2 | 1.96–2.22× | 0.92–1.25× |
| 3 | 2.72–3.03× | 1.04–1.25× |
| 4 | 3.23–3.50× | 1.01–1.26× |
| 8 | 4.77–5.13× | 0.69–1.30× |

**Correctness:** for every sequence and process count, the MPI background is bit-identical and all masks are pixel-identical to Sequential.

**Observations:**
- The computation scales well (about 5× with 8 processes).
- Rank 0 scatters every frame and gathers every mask, so on one machine the communication costs about as much as the computation. Including communication, the speedup stays around 1×; only PETS2006 (720×576) reaches 1.3×.

### 11.4 Input Size Results

**Test machine:** Intel Core i7-1255U (2 performance + 8 efficiency cores, 12 threads), Windows, MSYS2 g++ `-O2`, OpenCV 5, MS-MPI. Highway, first 600 frames resized to each size, 1 warm-up + 10 measured runs (median).

| Frame size | Sequential (s) | Best OpenMP (s) | OpenMP speedup | MPI 8 compute-only speedup | MPI with comm. (best P) |
|---|---:|---:|---:|---:|---:|
| 320×240 | 0.0513 | 0.0105 (8 thr) | 4.88× | 6.65× | 1.11× (P=2) |
| 640×480 | 0.1387 | 0.0385 (8 thr) | 3.61× | 7.10× | 1.59× (P=8) |
| 1280×720 | 0.4485 | 0.1362 (4 thr) | 3.29× | 4.01× | 1.45× (P=4) |
| 1920×1080 | 0.9810 | 0.2779 (8 thr) | 3.53× | 6.46× | 1.38× (P=4) |

All 44 configurations produced pixel-identical masks. Larger frames amortize fixed overheads better, especially for MPI. On this laptop, OpenMP stops improving after 6–8 threads because only 2 cores are high-performance cores.

### 11.5 Output Locations

```text
output/
├── sequential/<sequence>/                 # Sequential masks
├── openmp_scaling/<sequence>/threads_<n>/ # OpenMP masks
└── mpi/<sequence>/procs_<P>/              # MPI masks

results/
├── openmp_thread_scaling_and_performance_analysis.csv
├── sequential_openmp_pixel_comparison.csv
├── mpi_process_scaling_and_performance_analysis.csv
└── sequential_mpi_pixel_comparison.csv
```

---

## 12. Project Status

The Sequential, OpenMP and MPI implementations are complete, verified, and benchmarked on the four Baseline sequences and on four input sizes. The final report contains the full results, graphs and conclusion.
