cmake_minimum_required(VERSION 3.16)
project(ParallelBackgroundSubtraction LANGUAGES CXX)

# ------------------------------------------------------------
# Build with MSYS2 UCRT64 tools (C:\msys64\ucrt64\bin on PATH), from the project root:
#   pacman -S --needed mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build
# The executables are written to build/:
#   build/main.exe      (Sequential vs OpenMP)
#   build/main_mpi.exe  (Sequential vs MPI, only if MPI is found)
# Run them from the project root so datasets/, output/ and results/
# resolve as before, for example:  .\build\main.exe --threads 1,2,4,8
# ------------------------------------------------------------

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Timing results are meaningless without optimization.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs)
find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)

# Code shared by both programs (OpenCV is used only for image I/O).
add_library(bgs_common STATIC
    src/common/ImageIO.cpp
    src/common/Preprocessing.cpp
    src/common/Evaluation.cpp
    src/sequential/Sequential.cpp
)
target_include_directories(bgs_common PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(bgs_common PUBLIC ${OpenCV_LIBS})

# Sequential vs OpenMP
add_executable(main
    main.cpp
    src/openmp/OpenMP.cpp
)
target_link_libraries(main PRIVATE bgs_common OpenMP::OpenMP_CXX)

# Sequential vs MPI (launch with: mpiexec -n <P> main_mpi.exe)
if(MPI_CXX_FOUND)
    add_executable(main_mpi
        main_mpi.cpp
        src/mpi/MPI.cpp
    )
    target_link_libraries(main_mpi PRIVATE bgs_common MPI::MPI_CXX)
else()
    message(WARNING "MPI not found: main_mpi will not be built. Install MS-MPI (runtime + SDK).")
endif()
