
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

The selected sequences are organized into two categories:

- **Baseline:** Sequences with comparatively stable background conditions.
- **Dynamic Background:** Sequences containing background motion or other dynamic elements.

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

The four selected **Baseline** sequences have completed the Sequential implementation and visual mask inspection:

1. **Highway**
2. **Office**
3. **Pedestrians**
4. **PETS2006**

The OpenMP version is implemented and verified on all four Baseline sequences. The next stage is MPI. Dynamic Background sequences remain planned for later testing.

### 3.3 Background Initialization Per Sequence

Each sequence has its own background model because each sequence represents a different camera view and environment.

The first 20% of each sequence's frames are used to calculate its mean background. The generated files are saved under:

```text
output/preprocessing/<sequence>/mean_background.png
```

The background is calculated once per sequence and reused for all its foreground detection frames.

---

## 4. Technologies

| Technology | Purpose |
|---|---|
| C++ | Programming language |
| MSVC | C++ compiler |
| OpenCV | Image reading and writing |
| OpenMP | Shared-memory parallelism |
| MPI | Distributed-memory parallelism |
| Visual Studio Code | Development environment (optional) |

**OpenCV is used only for image reading and writing.** Background estimation, foreground detection, and parallel processing calculations are implemented manually using standard C++ data structures and operations.

---

## 5. Project Structure

```text
Parallel-Background-Subtraction/
│
├── datasets/
│   ├── baseline/
│   └── dynamicBackground/
│
├── include/
│   ├── ImageIO.h
│   ├── Preprocessing.h
│   ├── BackgroundSubtraction.h
│   └── OpenMP.h
│
├── output/
│   ├── preprocessing/
│   │   ├── highway/
│   │   ├── office/
│   │   ├── pedestrians/
│   │   └── PETS2006/
│   ├── sequential/
│   │   ├── highway/
│   │   ├── office/
│   │   ├── pedestrians/
│   │   └── PETS2006/
│   ├── inspection/
│   ├── openmp/
│   └── mpi/
│
├── results/
│
├── src/
│   ├── common/
│   │   ├── ImageIO.cpp
│   │   └── Preprocessing.cpp
│   ├── sequential/
│   │   └── Sequential.cpp
│   ├── openmp/
│   │   └── OpenMP.cpp
│   └── mpi/
│
├── main.cpp
└── README.md
```

The Sequential and OpenMP implementations are complete for all four selected Baseline sequences. The MPI directory is reserved for the upcoming MPI implementation.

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

## 8. Build and Run the Sequential Implementation

The current multi-sequence Sequential program performs the following operations for each selected Baseline sequence:

1. Loads the sequence frames as grayscale images.
2. Uses the first 20% of frames to calculate a separate mean background.
3. Saves the mean background image.
4. Processes the remaining 80% of frames using absolute pixel difference.
5. Applies the binary threshold (`TH = 30`) and saves one foreground mask per detection frame.
6. Verifies the generated mask count and saves beginning, middle, and end inspection samples.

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

From the project root directory, run:

```powershell
cl /std:c++17 /EHsc /I"include" /I"$env:OPENCV_DIR\build\include" main.cpp src\common\ImageIO.cpp src\common\Preprocessing.cpp src\sequential\Sequential.cpp /link /LIBPATH:"$env:OPENCV_DIR\build\x64\vc16\lib" opencv_world510.lib
```

If a different OpenCV version is installed, replace `opencv_world510.lib` with the matching library filename and adjust the library directory if necessary.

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

The implementations will be compared using:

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

Detection quality will be evaluated by comparing the generated foreground masks with their corresponding groundtruth masks.

The evaluation metrics include:

- Precision
- Recall
- F1-score

Groundtruth is used only for evaluation, not as an input to the background subtraction algorithm.

---

## 11. Results

Task progress and remaining work are tracked in [CHECKLIST.md](CHECKLIST.md).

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

**Timing note:** The reported per-sequence time covers foreground detection and mask saving. It excludes image loading and mean-background calculation. It is a Sequential result only; no OpenMP or MPI timing has been measured.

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
- The compute times are short (about 0.01–0.35 s), so small run-to-run variation is visible. Larger input sizes are planned for the final benchmark.

### 11.3 Output Locations

```text
output/
├── preprocessing/
│   ├── highway/mean_background.png
│   ├── office/mean_background.png
│   ├── pedestrians/mean_background.png
│   └── PETS2006/mean_background.png
├── sequential/
│   ├── highway/       # 1,360 masks
│   ├── office/        # 1,640 masks
│   ├── pedestrians/  # 880 masks
│   └── PETS2006/      # 960 masks
└── inspection/
    ├── highway/       # beginning, middle, end
    ├── office/        # beginning, middle, end
    ├── pedestrians/  # beginning, middle, end
    └── PETS2006/      # beginning, middle, end
```

---

## 12. Project Status

See [CHECKLIST.md](CHECKLIST.md) for the full task checklist, current status, and next steps.
