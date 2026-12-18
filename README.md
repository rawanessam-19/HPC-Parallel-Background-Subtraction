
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

The current implementation uses `TH = 30`. The background `B(x,y)` is kept as a `float` (the exact mean), so `|I - B| > TH` is evaluated without rounding the mean. All three versions use the same arithmetic.

The result is a binary foreground mask for each processed frame.

---

## 3. Dataset

The project uses the **CDnet 2014 (ChangeDetection.net) Dataset**.

The experiments use two categories:

- **Baseline**: sequences with comparatively stable backgrounds.
- **Dynamic Background**: sequences with moving water, trees and fountains. They are extra, more varied test inputs for the parallel versions, and they show the limits of a single mean background (see Sections 11.5 and 11.6).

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
- **`temporalROI.txt`**: The frame range CDnet uses for evaluation (used only by `scripts/accuracy_check.py`).

> **Important:** Groundtruth images must not be used for background estimation or foreground detection. They are reserved for evaluation.

### 3.2 Development and Testing Sequences

All three implementations (Sequential, OpenMP and MPI) are complete and verified on the four selected **Baseline** sequences:

1. **Highway**
2. **Office**
3. **Pedestrians**
4. **PETS2006**

They were also run and verified on the six **Dynamic Background** sequences: Boats, Canoe, Fall, Fountain01, Fountain02 and Overpass (see Section 11.5).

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
│   ├── baseline/
│   └── dynamicBackground/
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
│   ├── run_mpi_scaling.ps1    # sweep main_mpi.exe over process counts
│   ├── run_size_tests.ps1     # input-size tests (resize + OpenMP + MPI)
│   ├── plot_results.py        # makes the graphs in results/graphs/
│   ├── accuracy_check.py      # precision / recall / F1 against the groundtruth
│   └── accuracy_evaluation.py # full accuracy evaluation (P, R, F1, IoU, PWC) + threshold sweep
│
├── results/                   # timing and pixel-comparison CSV files
│   ├── baseline/
│   ├── dynamic_background/
│   ├── input_size_tests/
│   ├── graphs/
│   ├── screenshots/
│   └── accuracy/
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
- A C++17 compiler with OpenMP: Visual Studio Build Tools (MSVC), or MSYS2 g++ (UCRT64), which was used for the results in Section 11.
- OpenCV 5.x (64-bit), or a compatible OpenCV build.
- MS-MPI SDK and runtime for the MPI implementation.
- Visual Studio Code (optional).
- Python 3 with `opencv-python`, `numpy`, `pillow` and `matplotlib` (only for the scripts in `scripts/`).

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
cl /std:c++17 /EHsc /O2 /openmp /I"include" /I"$env:OPENCV_DIR\build\include" main.cpp src\common\ImageIO.cpp src\common\Preprocessing.cpp src\common\Evaluation.cpp src\sequential\Sequential.cpp src\openmp\OpenMP.cpp /link /LIBPATH:"$env:OPENCV_DIR\build\x64\vc16\lib" opencv_world510.lib
```

**Always build with optimization (`/O2`).** Unoptimized builds make the timing results meaningless.

### 8.5 Alternative Build with MSYS2 g++ (UCRT64)

If MSVC is not available, MSYS2 g++ with the MSYS2 OpenCV package can be used:

```bat
C:\msys64\usr\bin\bash -lc "pacman -S --needed --noconfirm mingw-w64-ucrt-x86_64-opencv"

g++ -std=c++17 -O2 -fopenmp -Iinclude -IC:/msys64/ucrt64/include/opencv5 main.cpp src/common/ImageIO.cpp src/common/Preprocessing.cpp src/common/Evaluation.cpp src/sequential/Sequential.cpp src/openmp/OpenMP.cpp -lopencv_imgcodecs -lopencv_core -o main.exe
```

`C:\msys64\ucrt64\bin` must be on `PATH` at run time so the OpenCV DLLs are found. Use the `opencv4` include folder instead if an OpenCV 4.x package is installed.

### 8.6 Run

```powershell
.\main.exe                                   # all defaults
.\main.exe --help                            # list options
.\main.exe --sequences highway --threads 1,2,4,8 --reps 3
.\main.exe --threads 1,2,4,6,8,10,12,16 --reps 5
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

Run the program from the project root so that relative paths resolve correctly. The program writes its CSV files directly into `results/` (overwriting them); the committed Baseline results were then moved to `results/baseline/`.

**Dynamic Background run.** To test the Dynamic Background sequences without overwriting other CSVs, run from a separate folder under `output/` and copy the CSVs afterwards:

```powershell
$P = (Get-Location).Path
$run = "$P\output\dynamic-run"; $seqs = "boats,canoe,fall,fountain01,fountain02,overpass"
New-Item -ItemType Directory -Force $run | Out-Null; Push-Location $run
& "$P\main.exe" --dataset "$P\datasets\dynamicBackground" --sequences $seqs --threads 1,2,4,6,8,10,12,16 --reps 5
& "$P\scripts\run_mpi_scaling.ps1" -Exe "$P\main_mpi.exe" -Processes 1,2,3,4,7,8 -ExtraArgs '--dataset',"$P\datasets\dynamicBackground",'--sequences',$seqs,'--reps','5'
Pop-Location
New-Item -ItemType Directory -Force results\dynamic_background | Out-Null
Copy-Item "$run\results\*.csv" results\dynamic_background\ -Force
```

**Input-size run.** `scripts/run_size_tests.ps1` resizes the first 600 Highway frames and runs both programs inside `output/size-tests/` (see the comments at the top of the script). Its merged CSVs are then copied to `results/input_size_tests/`.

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
| `MPI_Algorithm_WithComm_s` | Background stage wall time + detection wall time (**communication and waiting included, counted once**; saving excluded) |
| `MPI_EndToEnd_s` | Background stage + detection, communication and saving (image loading excluded) |

Every total (algorithm, with communication, end-to-end) is the **median of the per-run totals**, not the sum of the medians of its parts.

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
.\scripts\run_mpi_scaling.ps1 -Processes 1,2,3,4,7,8 -ExtraArgs '--reps','5'   # sweep over process counts
```

Options: `--dataset`, `--sequences`, `--reps`, `--ratio`, `--threshold` (same meaning as in `main.exe`).

Outputs:

```text
output/mpi/<sequence>/procs_<P>/                         # MPI masks
results/mpi_process_scaling_and_performance_analysis.csv  # appended per launch
results/sequential_mpi_pixel_comparison.csv               # appended per launch
```

The CSV files are **appended** (in `results/`), so a sweep over process counts collects all rows in one file. `run_mpi_scaling.ps1` deletes the old files first, unless you pass `-KeepOldResults`.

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

Correctness of the parallel versions is verified by comparing them with the Sequential output (bit-identical background, pixel-identical masks). Detection quality against the CDnet groundtruth (Precision, Recall, F1-score) is measured on a sample of frames by `scripts/accuracy_check.py` (see Section 11.6).

Groundtruth is used only for evaluation, not as an input to the background subtraction algorithm.

---

## 11. Results

All results below come from the final code, on one machine:

**Test machine:** Intel Core i7-11800H (8 physical cores, 16 logical threads), Windows 10, MSYS2 g++ 16.2 `-O2`, OpenCV 5, MS-MPI 10.1.
**Method:** each configuration has 1 warm-up run plus N measured runs (N = 5 for the Baseline and Dynamic Background sequences, N = 10 for the input sizes), and the median is reported. Speedups are against the Sequential version measured in the same run. Graphs are in `results/graphs/` (made by `scripts/plot_results.py`).

**Test coverage:** 192 configurations in total, all with a bit-identical background and pixel-identical masks (0 mismatched pixels):

| Experiment | Inputs | OpenMP threads | MPI processes | Configurations |
|---|---|---|---|---:|
| Baseline | 4 CDnet sequences | 1, 2, 4, 6, 8, 10, 12, 16 | 1, 2, 3, 4, 7, 8 | 56 |
| Dynamic Background | 6 CDnet sequences | 1, 2, 4, 6, 8, 10, 12, 16 | 1, 2, 3, 4, 7, 8 | 84 |
| Input sizes | Highway at 4 frame sizes | 1, 2, 4, 6, 8, 10, 12, 16 | 1, 2, 4, 7, 8 | 52 |

### 11.1 Sequential Baseline Results

| Sequence | Total frames | Background frames (20%) | Detection frames / masks | Dimensions | Algorithm time (s) | End-to-end time incl. saving (s) |
|---|---:|---:|---:|---:|---:|---:|
| Highway | 1,700 | 340 | 1,360 | 320 × 240 | 0.0960 | 0.5532 |
| Office | 2,050 | 410 | 1,640 | 360 × 240 | 0.1293 | 0.7031 |
| Pedestrians | 1,099 | 219 | 880 | 360 × 240 | 0.0691 | 0.3476 |
| PETS2006 | 1,200 | 240 | 960 | 720 × 576 | 0.3488 | 1.3632 |
| **Total** | **6,049** | **1,209** | **4,840** | — | **0.6432** | **2.9671** |

*Algorithm time* = background estimation + foreground detection. *End-to-end* also includes writing the masks to disk. Image loading is not timed. Totals are sums of the per-sequence medians.

Writing the PNG masks takes most of the end-to-end time, so the algorithm time is the fairest measure of the parallel computation.

### 11.2 OpenMP Results

**Algorithm speedup** (efficiency in brackets):

| Threads | Highway | Office | Pedestrians | PETS2006 |
|---:|---:|---:|---:|---:|
| 1 | 1.01× (101%) | 1.01× (101%) | 1.01× (101%) | 1.05× (105%) |
| 2 | 1.67× (84%) | 1.73× (87%) | 1.85× (93%) | 2.00× (100%) |
| 4 | 2.42× (61%) | 2.49× (62%) | 2.95× (74%) | 3.78× (95%) |
| 6 | 3.00× (50%) | 3.02× (50%) | 3.66× (61%) | 4.03× (67%) |
| 8 | 2.95× (37%) | 2.97× (37%) | 3.98× (50%) | 4.57× (57%) |
| 10 | 2.96× (30%) | 3.06× (31%) | 4.63× (46%) | 4.93× (49%) |
| 12 | 3.13× (26%) | 3.16× (26%) | 4.23× (35%) | **5.11× (43%)** |
| 16 | 3.09× (19%) | 3.14× (20%) | 4.10× (26%) | 4.17× (26%) |

**Best end-to-end speedup** (including mask saving): 2.1× (Highway), 2.1× (Office), 1.9× (Pedestrians), 4.1× (PETS2006).

**Correctness:** for every sequence and thread count, the OpenMP background is bit-identical to Sequential and all masks match pixel by pixel (0 mismatched pixels).

**Observations:**
- Scaling is close to linear up to 2 threads, and up to 4 threads for the largest sequence (PETS2006, 95% efficiency).
- The small 320×240 / 360×240 sequences level off at about 3× after 6 threads. Each frame is only ~77–86 K pixels, so the parallel region is too short to hide the thread start-up and synchronization costs.
- PETS2006 (720×576, 5.4× more pixels per frame) scales the furthest, up to 5.1× with 12 threads.
- The per-pixel work is one subtraction and one comparison, so the kernel is limited by memory bandwidth rather than computation. Adding threads past the point where memory is saturated does not help.
- 16 threads is slower than 12 for every sequence. The CPU has 8 physical cores, so beyond 8 threads, hyper-threads share a core, and the OS also needs CPU time.

### 11.3 MPI Results

| Processes | Compute-only speedup (range over the 4 sequences) | Speedup including communication | End-to-end speedup |
|---:|---:|---:|---:|
| 1 | 1.04–1.06× | 0.91–0.93× | 0.93–0.99× |
| 2 | 1.98–2.07× | 1.22–1.33× | 1.01–1.04× |
| 3 | 2.88–2.97× | 1.42–1.50× | 1.01–1.07× |
| 4 | 3.01–3.98× | 1.34–1.74× | 0.95–1.10× |
| 7 | 4.96–5.52× | 1.17–1.92× | 0.81–1.05× |
| 8 | 5.48–5.72× | 1.11–1.79× | 0.79–1.00× |

P = 3 and P = 7 do not divide the image heights evenly (for example 240 rows / 7), so they test the uneven row split.

**Correctness:** for every sequence and process count (including the uneven splits), the MPI background is bit-identical and all masks are pixel-identical to Sequential.

**Observations:**
- The computation scales well: about 5.5–5.7× with 8 processes.
- Rank 0 scatters every frame and gathers every mask, so communication costs about as much as the computation. Including communication, the best speedup is 1.5× for the small sequences (P = 3) and 1.9× for PETS2006 (P = 7).
- With P = 1 the communication overhead makes MPI slightly slower than Sequential (0.91–0.93×).
- End-to-end, MPI is about as fast as Sequential, because only rank 0 writes the masks.

### 11.4 Input Size Results

Highway, first 600 frames resized to each size, 1 warm-up + 10 measured runs (median).

| Frame size | Sequential (s) | Best OpenMP (s) | Best OpenMP speedup | MPI P=8 compute-only speedup | Best MPI speedup incl. communication |
|---|---:|---:|---:|---:|---:|
| 320×240 | 0.0334 | 0.0064 (12 thr) | 5.19× | 5.54× | 1.46× (P=4) |
| 640×480 | 0.1329 | 0.0228 (12 thr) | 5.83× | 5.70× | 1.86× (P=7) |
| 1280×720 | 0.3766 | 0.0706 (6 thr) | 5.34× | 5.02× | 1.31× (P=7) |
| 1920×1080 | 0.8615 | 0.1477 (8 thr) | 5.83× | 4.91× | 1.53× (P=4) |

All 52 configurations (32 OpenMP, 20 MPI) produced pixel-identical masks.

**Observations:**
- The Sequential time grows linearly with the number of pixels (0.08 MP → 2.07 MP: 27× more pixels, 26× more time).
- OpenMP reaches 5.2–5.8× at every size. With larger frames, the best result needs fewer threads (6–8), because the memory bandwidth is used up earlier.
- MPI compute scales up to 7 processes (6.3× at 640×480). At P = 8, rank 0 does its own share of the work and also all the communication, so it becomes the bottleneck.
- Including communication, MPI stays at 1.3–1.9×, because every frame and every mask goes through rank 0. On one machine, OpenMP's shared memory avoids this copying, so OpenMP is the better choice here. MPI would pay off on several machines, where each node could read its own part of the data.

### 11.5 Dynamic Background Results

The same tests were run on all six CDnet 2014 **Dynamic Background** sequences (moving water, trees and fountains), with 1 warm-up + 5 measured runs (median). These sequences are longer and partly larger than the Baseline ones, so they test the implementations on more varied inputs.

| Sequence | Total frames | Background frames (20%) | Masks | Dimensions | Sequential algorithm time (s) |
|---|---:|---:|---:|---:|---:|
| Boats | 7,999 | 1,599 | 6,400 | 320 × 240 | 0.4598 |
| Canoe | 1,189 | 237 | 952 | 320 × 240 | 0.0668 |
| Fall | 4,000 | 800 | 3,200 | 720 × 480 | 0.9570 |
| Fountain01 | 1,184 | 236 | 948 | 432 × 288 | 0.1073 |
| Fountain02 | 1,499 | 299 | 1,200 | 432 × 288 | 0.1352 |
| Overpass | 3,000 | 600 | 2,400 | 320 × 240 | 0.1665 |
| **Total** | **18,871** | **3,771** | **15,100** | — | **1.8926** |

**OpenMP algorithm speedup:**

| Threads | Boats | Canoe | Fall | Fountain01 | Fountain02 | Overpass |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.01× | 1.03× | 1.03× | 1.04× | 1.03× | 1.00× |
| 2 | 1.50× | 1.94× | 1.94× | 1.98× | 1.98× | 1.63× |
| 4 | 2.16× | 3.17× | 3.17× | 3.06× | 3.35× | 2.32× |
| 6 | 2.28× | 3.75× | 3.56× | 3.56× | 3.72× | 2.85× |
| 8 | 2.37× | 4.04× | 4.33× | 4.30× | **4.34×** | 2.59× |
| 10 | 2.37× | **4.65×** | **4.35×** | **4.40×** | 4.19× | 2.69× |
| 12 | 2.41× | 4.35× | 4.28× | 4.21× | 3.64× | 2.71× |
| 16 | **2.66×** | 4.21× | 4.28× | 4.33× | 4.01× | **2.85×** |

**MPI speedup** (best process count in brackets):

| Sequence | Compute-only speedup | Speedup incl. communication |
|---|---:|---:|
| Boats | 5.29× (P=8) | 1.29× (P=4) |
| Canoe | 5.68× (P=7) | 1.51× (P=3) |
| Fall | 5.01× (P=8) | 1.13× (P=2) |
| Fountain01 | 5.92× (P=7) | 1.76× (P=4) |
| Fountain02 | 5.65× (P=8) | 1.71× (P=4) |
| Overpass | 5.42× (P=8) | 1.39× (P=3) |

**Correctness:** all 84 configurations (48 OpenMP, 36 MPI) produced a bit-identical background and pixel-identical masks (0 mismatched pixels).

**Observations:**
- The parallel behaviour matches the Baseline results: OpenMP reaches 4.3–4.7× on the medium sequences, and MPI computation scales to 5–6×.
- Boats (8,000 frames) and Overpass (3,000 frames) at 320×240 level off below 3× with OpenMP, like Highway and Office. Small frames give each thread little work per parallel region, and the kernel is limited by memory bandwidth.
- Fall has the largest frames (720×480), so it sends the most data per frame. Including communication, MPI is no faster than Sequential from P = 3 upwards (0.83–0.99×).
- Detection quality is poor on these scenes (Section 11.6), but this does not affect the parallel results: all three versions produce the same masks.

### 11.6 Detection Quality

`scripts/accuracy_check.py` compares the Sequential masks with the CDnet groundtruth on every 25th frame inside each sequence's temporal ROI (`temporalROI.txt`). Pixels marked as shadow or unknown in the groundtruth are ignored. The parallel masks are pixel-identical, so they have exactly the same quality.

| Category | Sequence | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Baseline | Highway | 0.77 | 0.80 | 0.78 |
| Baseline | Office | 0.87 | 0.92 | 0.89 |
| Baseline | Pedestrians | 0.79 | 0.90 | 0.84 |
| Baseline | PETS2006 | 0.65 | 0.76 | 0.70 |
| Dynamic Background | Boats | 0.04 | 0.76 | 0.08 |
| Dynamic Background | Canoe | 0.17 | 0.86 | 0.28 |
| Dynamic Background | Fall | 0.06 | 0.79 | 0.11 |
| Dynamic Background | Fountain01 | 0.01 | 0.59 | 0.02 |
| Dynamic Background | Fountain02 | 0.06 | 0.73 | 0.11 |
| Dynamic Background | Overpass | 0.16 | 0.78 | 0.27 |

On the Baseline sequences the mean background works well (F1 0.70–0.89). On the Dynamic Background sequences, recall stays high (the moving objects are found), but precision drops to 0.01–0.17: moving water, leaves and fountains differ from the mean by more than `TH`, so they are marked as foreground. This is a limit of the single-mean background model, as the project description says (it works only for small motion changes), not of the parallel implementations. A per-pixel model such as a Gaussian mixture would be needed for these scenes.

### 11.7 Input and Output Screenshots

For each sequence, the input frames are in `<dataset>/<sequence>/input/`. `main.exe` saves the estimated mean background as `output/sequential/<sequence>_background.png` and one foreground mask per detection frame as `output/sequential/<sequence>/<frame>_mask.png`.

The figures below show an input frame, the mean background `B` (first 20% of the frames) and the foreground mask `|B - X| > TH` with `TH = 30`. They were computed in Python with the same formulas as the C++ code, not captured from the C++ programs.

**Highway** (frame 900, M = 340):

![Highway input, background and mask](results/screenshots/highway_panel.png)

**Pedestrians** (frame 600, M = 219):

![Pedestrians input, background and mask](results/screenshots/pedestrians_panel.png)

The moving cars and the walking person are white in the mask, and most of the static scene is removed. On Highway some of the tree leaves also pass the threshold, which is the small-motion limit of the mean-background method described in Section 11.6.

<!-- Optional: save a screenshot of the program runs as results/screenshots/terminal.png, then move this line out of the comment:
![Terminal output of the Sequential, OpenMP and MPI runs](results/screenshots/terminal.png)
-->

### 11.8 Accuracy Evaluation

`scripts/accuracy_evaluation.py` scores the masks against the CDnet groundtruth on **every** detection frame inside each sequence's temporal ROI (not a sample), and adds IoU, Specificity and PWC (percentage of wrong classifications, the CDnet ranking measure) to Precision, Recall and F1. It builds the background and masks with the same arithmetic as the C++ code, and with `--mask-root output/sequential` it scores the masks written by `main.exe` instead. Groundtruth pixels marked as shadow, unknown or outside the ROI are ignored. The Sequential, OpenMP and MPI masks are pixel-identical, so the scores are the same for all three versions.

```powershell
python scripts/accuracy_evaluation.py --dataset datasets/baseline --sequences highway,pedestrians
```

**Scores at the threshold used by the programs (`TH = 30`, `M` = first 20% of the frames):**

| Sequence | Scored frames | Precision | Recall | F1 | IoU | Specificity | PWC (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Highway | 1,231 | 0.778 | 0.796 | 0.787 | 0.649 | 0.986 | 2.57 |
| Pedestrians | 800 | 0.793 | 0.898 | 0.842 | 0.727 | 0.998 | 0.33 |

These agree with the sampled F1 in Section 11.6 (0.78 and 0.84).

**Choosing the threshold.** The spec leaves `TH` to be tuned on the visual results, so the script also scores a range of thresholds (`results/accuracy/threshold_sweep.csv`):

![F1 against threshold](results/accuracy/f1_vs_threshold.png)

| TH | Highway P / R / F1 | Pedestrians P / R / F1 |
|---:|---|---|
| 10 | 0.16 / 0.93 / 0.28 | 0.14 / 0.96 / 0.25 |
| 20 | 0.50 / 0.87 / 0.63 | 0.44 / 0.93 / 0.60 |
| **30** | **0.78 / 0.80 / 0.79** | **0.79 / 0.90 / 0.84** |
| 40 | 0.90 / 0.72 / 0.80 | 0.94 / 0.86 / 0.90 |
| 60 | 0.97 / 0.57 / 0.72 | 0.99 / 0.79 / 0.88 |

A low threshold finds almost every moving pixel (high recall) but also marks noise and small background changes (low precision). A high threshold removes the noise but misses parts of objects whose intensity is close to the background. F1 peaks at `TH = 35` for Highway (0.80) and `TH = 40` for Pedestrians (0.90). `TH = 30` is within 0.02 F1 of the best on Highway and keeps a higher recall, so it is a good single value for all sequences; it can be changed with `--threshold`.

Outputs: `results/accuracy/accuracy_summary.csv`, `results/accuracy/threshold_sweep.csv`, `results/accuracy/f1_vs_threshold.png`.

### 11.9 Output Locations

```text
output/                                    # generated, not in git
├── sequential/<sequence>/                 # Sequential masks (Baseline)
├── sequential/<sequence>_background.png   # estimated mean background
├── openmp_scaling/<sequence>/threads_<n>/ # OpenMP masks (Baseline)
├── mpi/<sequence>/procs_<P>/              # MPI masks (Baseline)
├── dynamic-run/                           # Dynamic Background run (masks + CSVs)
└── size-tests/                            # input-size tests (resized frames, runs, logs)

results/                                   # in git
├── baseline/                              # Baseline CSVs (4 sequences)
├── dynamic_background/                    # Dynamic Background CSVs (6 sequences)
├── input_size_tests/                      # input-size CSVs (per size + merged)
├── graphs/                                # made by scripts/plot_results.py
├── screenshots/                           # input / background / mask figures
└── accuracy/                              # accuracy scores and threshold sweep
```

---

## 12. Conclusion

- All three versions (Sequential, OpenMP, MPI) produce identical results on 10 CDnet sequences and 4 frame sizes, for every thread and process count tested (192 configurations).
- **OpenMP** is the best choice on one machine: 3–5.8× faster than Sequential, with no data copying. Its speedup is limited by memory bandwidth and by the 8 physical cores.
- **MPI** computation scales as well as OpenMP (5–6× with 7–8 processes), but sending every frame and mask through rank 0 limits the real speedup to 1.1–1.9×. MPI would only pay off on several machines.
- Larger frames give the parallel versions more work per step, so they scale better. Very small frames level off early.
- The mean-background model works well on the Baseline scenes (F1 0.70–0.89; IoU 0.65 on Highway and 0.73 on Pedestrians over every scored frame) but not on dynamic backgrounds (F1 ≤ 0.28). That is a limit of the method, not of the parallelization.
