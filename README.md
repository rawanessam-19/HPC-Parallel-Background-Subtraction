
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

The next implementation stage is to develop and test the OpenMP version, followed by MPI. Dynamic Background sequences remain planned for later testing.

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
│   └── BackgroundSubtraction.h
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
│   └── mpi/
│
├── main.cpp
└── README.md
```

The Sequential implementation is currently complete for all four selected Baseline sequences. The OpenMP and MPI directories are reserved for the upcoming parallel implementations.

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

### 8.4 Run

```powershell
.\main.exe
```

The current program runs the four configured Baseline sequences:

- Highway
- Office
- Pedestrians
- PETS2006

For each sequence, the initialization size is calculated as 20% of that sequence's frame count. The foreground threshold is `TH = 30`.

Outputs are saved under:

```text
output/preprocessing/
output/sequential/
output/inspection/
```

Run the program from the project root so that relative paths resolve correctly.

---

## 9. Implementation Approaches

### 9.1 Sequential

The Sequential implementation processes each sequence using one thread and serves as the correctness and performance baseline.

It is implemented and tested on Highway, Office, Pedestrians, and PETS2006.

### 9.2 OpenMP

The OpenMP implementation will distribute image-processing work among multiple threads that share the same memory.

### 9.3 MPI

The MPI implementation will divide the workload among multiple processes. It must handle uneven data partitions and gather the processed output.

All three approaches will use the same background model, detection threshold, and test frames to ensure a fair comparison.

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

## 11. Current Implementation Status

| Component | Status |
|---|---|
| Project folder structure | Prepared |
| CDnet 2014 dataset organization | Prepared |
| MSVC configuration | Tested |
| OpenCV configuration | Tested |
| Image loading and saving | Implemented and tested |
| Grayscale image handling and dimension validation | Implemented and tested |
| Mean background calculation | Implemented and tested |
| Separate 20% background initialization per sequence | Completed |
| Sequential foreground detection (`TH = 30`) | Completed |
| Sequential mask generation | Completed for all four Baseline sequences |
| Sequential mask-count verification | Completed |
| Visual inspection of beginning, middle, and end masks | Completed for all four Baseline sequences |
| OpenMP implementation | Pending |
| MPI implementation | Pending |
| Pixel-by-pixel comparison across implementations | Pending |
| Groundtruth-based accuracy evaluation | Pending |
| OpenMP and MPI performance measurements | Pending |
| Speedup and efficiency analysis | Pending |
| Dynamic Background sequence testing | Pending |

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

### 11.2 Output Locations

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

## 12. Remaining Work and Next Steps

The setup, preprocessing, and Sequential testing stages for the four selected Baseline sequences are complete.

The next development stage is **OpenMP parallelization**:

1. Parallelize mean-background estimation using OpenMP.
2. Parallelize foreground difference calculation and thresholding.
3. Make the thread count configurable and test supported thread counts (for example, 1, 2, 4, and 8).
4. Generate masks using the same inputs and parameters as the Sequential implementation.
5. Compare OpenMP masks pixel by pixel against the Sequential masks.
6. Record OpenMP execution times using a clearly defined timing scope.

After OpenMP, implement MPI:

7. Distribute image or pixel regions among MPI processes and handle uneven workload distribution.
8. Gather the processed regions and reconstruct complete masks.
9. Make the process count configurable and test multiple process counts.
10. Compare MPI masks pixel by pixel against the Sequential masks.
11. Record MPI execution times.

Then complete evaluation and reporting:

12. Verify CDnet input-to-groundtruth frame mapping and ROI rules.
13. Calculate TP, FP, TN, FN, Precision, Recall, and F1-score on valid groundtruth pixels.
14. Test the selected Dynamic Background sequences.
15. Repeat performance runs, calculate speedup and parallel efficiency, and present the results.
16. Complete the final report and submission checks, including the instructor/TA policy on AI-generated implementation code.

The final project goal remains to compare the correctness and performance of the Sequential, OpenMP, and MPI implementations using the same background subtraction method and consistent experimental settings.
