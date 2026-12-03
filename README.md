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

For the current Highway experiment:

| Parameter | Value |
|---|---:|
| Total frames | 1,700 |
| Background initialization frames (M) | 340 |
| Background initialization ratio | 20% |
| Remaining frames for detection | 1,360 |
| Foreground detection ratio | 80% |

The first 340 frames are used to calculate one mean background image for the Highway sequence. The remaining 1,360 frames are reserved for foreground detection.

This is the current experimental configuration and may be evaluated against alternative initialization sizes later.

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

### 3.2 Development and Testing Sequence

**Highway (CDnet 2014 / Baseline)** is the primary sequence for development and initial algorithm testing.

The planned testing order is:

1. **Highway:** Initial development, debugging, and comparison of Sequential, OpenMP, and MPI.
2. **Pedestrians, Office, and PETS2006:** Additional Baseline testing.
3. **Dynamic Background sequences:** Testing under more challenging background conditions.

The earlier Image I/O verification successfully loaded **2,050 frames from Office**. This was an I/O verification test only. Highway remains the primary development sequence.

### 3.3 Background Initialization Per Sequence

Each sequence has its own background model because each sequence represents a different camera view and environment.

For example:

- Highway produces `highway_mean_background.png`.
- Office produces its own mean background image.
- Pedestrians produces its own mean background image.

The background is calculated once per sequence and reused for all its foreground detection frames.

---

## 4. Technologies

| Technology | Purpose |
|---|---|
| C++ | Programming language |
| MSVC | C++ compiler |
| OpenCV | Image reading, writing, and storage |
| OpenMP | Shared-memory parallelism |
| MPI | Distributed-memory parallelism |
| Visual Studio Code | Development environment (optional) |

**OpenCV is used only for image reading, writing, and storage.** Background estimation, foreground detection, and parallel processing calculations are implemented manually in C++.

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
│   └── Preprocessing.h
│
├── output/
│   ├── preprocessing/
│   │   └── highway_mean_background.png
│   ├── sequential/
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
│   ├── openmp/
│   └── mpi/
│
├── main.cpp
└── README.md
```

The structure will be extended as the foreground detection and parallel implementations are developed.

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

The actual installation paths are machine-specific and should not be committed to the repository.

---

## 8. Build and Run the Preprocessing Stage

The current implementation performs the following operations:

1. Loads all frames from the selected input sequence.
2. Reads images as grayscale.
3. Validates image dimensions and frame consistency.
4. Calculates the mean background using the first `M` frames.
5. Converts the floating-point background into an 8-bit grayscale image.
6. Saves the resulting mean background image.

It does not yet perform foreground detection.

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
cl /std:c++17 /EHsc /I"include" /I"$env:OPENCV_DIR\build\include" main.cpp src\common\ImageIO.cpp src\common\Preprocessing.cpp /link /LIBPATH:"$env:OPENCV_DIR\build\x64\vc16\lib" opencv_world510.lib
```

If a different OpenCV version is installed, replace `opencv_world510.lib` with the matching library filename and adjust the library directory if necessary.

### 8.4 Run

```powershell
.\main.exe
```

By default, the program reads:

```text
datasets/baseline/highway/input
```

The current background initialization parameter is:

```cpp
const int M = 340;
```

The generated mean background image is saved to:

```text
output/preprocessing/highway_mean_background.png
```

Run the program from the project root so that relative paths resolve correctly.

### 8.5 Select a Different Sequence or Output Folder

The program accepts two optional command-line arguments:

```powershell
.\main.exe "path/to/input/folder" "path/to/output/folder"
```

For example:

```powershell
.\main.exe "datasets/baseline/office/input" "output/preprocessing/office"
```

The paths are relative to the project root. Absolute paths can also be supplied.

The current implementation uses the same configured `M` value for the selected sequence. The initialization size must be adjusted if a different experiment is required.

---

## 9. Implementation Approaches

### 9.1 Sequential

The Sequential implementation will process the foreground detection workload using one thread and serve as the performance baseline.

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
| Image loading | Implemented and tested |
| Grayscale image loading | Implemented and tested |
| Image dimension validation | Implemented |
| Image saving | Implemented and tested |
| Mean background calculation | Implemented and tested |
| Background image conversion | Implemented and tested |
| Highway background initialization (340 frames) | Completed |
| Sequential foreground detection | Pending |
| OpenMP foreground detection | Pending |
| MPI foreground detection | Pending |
| Output mask generation | Pending |
| Groundtruth-based accuracy evaluation | Pending |
| Execution-time measurement | Pending |
| Speedup and efficiency analysis | Pending |
| Testing on additional Baseline sequences | Pending |
| Testing on Dynamic Background sequences | Pending |

### 11.1 Completed Image I/O Verification

The earlier Image I/O verification used the **Office** sequence from CDnet 2014 / Baseline.

| Item | Verified Result |
|---|---:|
| Dataset | CDnet 2014 |
| Category | Baseline |
| Sequence | Office |
| Frames loaded | 2,050 |
| Frame width | 360 pixels |
| Frame height | 240 pixels |
| Input mode | Grayscale |
| Image saving | Successful |

This was an earlier I/O test and is separate from the current Highway preprocessing implementation.

### 11.2 Completed Highway Preprocessing

The current preprocessing implementation was successfully compiled and executed using MSVC and OpenCV.

| Item | Verified Result |
|---|---:|
| Dataset | CDnet 2014 |
| Category | Baseline |
| Sequence | Highway |
| Total frames loaded | 1,700 |
| Frame width | 320 pixels |
| Frame height | 240 pixels |
| Input mode | Grayscale |
| Background initialization frames | 340 |
| Background initialization ratio | 20% |
| Remaining detection frames | 1,360 |
| Image saving | Successful |
| Generated output | `output/preprocessing/highway_mean_background.png` |

**Generated output:** One mean background image representing the Highway scene, calculated from the first 340 input frames.

The image was visually inspected successfully.

---

## 12. Remaining Work and Project Goal

The next development stage is **Sequential Foreground Detection**.

The remaining implementation plan is:

1. Implement foreground detection using the generated mean background.
2. Process the remaining 1,360 Highway frames.
3. Generate and save one binary foreground mask per detection frame.
4. Verify the generated masks visually.
5. Implement the same detection algorithm using OpenMP.
6. Implement the same detection algorithm using MPI.
7. Verify that the three implementations produce equivalent results.
8. Measure execution time for each implementation.
9. Calculate speedup and parallel efficiency.
10. Evaluate detection accuracy using CDnet groundtruth.
11. Repeat testing on additional Baseline and Dynamic Background sequences.
12. Analyze the results and prepare the final project report.

The final goal is to implement the same background subtraction method using **Sequential, OpenMP, and MPI**, then compare their correctness and performance across the selected CDnet 2014 sequences.