"""Make the result graphs from the CSV files in results/.

Run from the project root:
    python scripts/plot_results.py
Needs: matplotlib
Writes PNG files to results/graphs/.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "results"
OUT = os.path.join(RES, "graphs")
os.makedirs(OUT, exist_ok=True)

MACHINE = "Intel Core i7-11800H (8 cores / 16 threads). Algorithm time = background estimation + foreground detection."
BASELINE = ["highway", "office", "pedestrians", "PETS2006"]
DYNAMIC = ["boats", "canoe", "fall", "fountain01", "fountain02", "overpass"]
SIZES = ["320x240", "640x480", "1280x720", "1920x1080"]
COLORS = ["#7fb3e8", "#3a87d6", "#1d5fa8", "#0b2f66", "#d9822b", "#8c4a14"]
MARKERS = ["o", "s", "^", "D", "v", "P"]


def read(*parts):
    with open(os.path.join(RES, *parts), newline="") as f:
        return list(csv.DictReader(f))


def save(fig, ax, name, xlabel, ylabel, title, xticks):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.set_xticks(xticks)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e5e5e5")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.01, 0.01, MACHINE, fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


def speedup_plot(rows, group_key, groups, x_key, y_key, title, xlabel, name, comm_key=None):
    """One line per sequence or size. With comm_key, a dotted line adds the
    speedup including communication (MPI)."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    xs_all = sorted({int(r[x_key]) for r in rows})
    ax.plot(xs_all, xs_all, "--", color="#999999", label="Ideal (linear)")
    for i, g in enumerate(groups):
        rs = sorted((r for r in rows if r[group_key] == g), key=lambda r: int(r[x_key]))
        xs = [int(r[x_key]) for r in rs]
        label = g.replace("x", "×") if group_key == "Size" else g
        ax.plot(xs, [float(r[y_key]) for r in rs], marker=MARKERS[i], color=COLORS[i],
                linewidth=2, label=label + (" compute only" if comm_key else ""))
        if comm_key:
            ax.plot(xs, [float(r[comm_key]) for r in rs], marker=MARKERS[i], color=COLORS[i],
                    linewidth=1.5, linestyle=":", label=label + " incl. communication")
    ax.legend(frameon=False, fontsize=8 if comm_key else 10, ncol=2 if comm_key else 1)
    save(fig, ax, name, xlabel, "Speedup vs Sequential", title, xs_all)


# Baseline sequences
speedup_plot(read("baseline", "openmp_thread_scaling_and_performance_analysis.csv"),
             "Sequence", BASELINE, "Threads", "Algorithm_Speedup",
             "OpenMP speedup, Baseline sequences (median of 5 runs)", "OpenMP threads",
             "baseline_openmp_speedup.png")
speedup_plot(read("baseline", "mpi_process_scaling_and_performance_analysis.csv"),
             "Sequence", BASELINE, "Processes", "ComputeOnly_Speedup",
             "MPI speedup, Baseline sequences (median of 5 runs)", "MPI processes",
             "baseline_mpi_speedup.png", comm_key="WithComm_Speedup")

# Dynamic Background sequences
speedup_plot(read("dynamic_background", "openmp_thread_scaling_and_performance_analysis.csv"),
             "Sequence", DYNAMIC, "Threads", "Algorithm_Speedup",
             "OpenMP speedup, Dynamic Background sequences (median of 5 runs)", "OpenMP threads",
             "dynamic_openmp_speedup.png")
speedup_plot(read("dynamic_background", "mpi_process_scaling_and_performance_analysis.csv"),
             "Sequence", DYNAMIC, "Processes", "ComputeOnly_Speedup",
             "MPI speedup, Dynamic Background sequences (median of 5 runs)", "MPI processes",
             "dynamic_mpi_speedup.png", comm_key="WithComm_Speedup")

# Input sizes (highway, first 600 frames)
omp_s = read("input_size_tests", "openmp_all_sizes.csv")
mpi_s = read("input_size_tests", "mpi_all_sizes.csv")
speedup_plot(omp_s, "Size", SIZES, "Threads", "Algorithm_Speedup",
             "OpenMP speedup by input size (highway, 600 frames, median of 10 runs)",
             "OpenMP threads", "openmp_speedup_by_size.png")
speedup_plot(mpi_s, "Size", SIZES, "Processes", "ComputeOnly_Speedup",
             "MPI speedup by input size (highway, 600 frames, median of 10 runs)",
             "MPI processes", "mpi_speedup_by_size.png", comm_key="WithComm_Speedup")

# Algorithm time vs frame size
fig, ax = plt.subplots(figsize=(9, 5.5))
mp = [int(s.split("x")[0]) * int(s.split("x")[1]) / 1e6 for s in SIZES]
seq_t, omp_t, mpi_c, mpi_w = [], [], [], []
for s in SIZES:
    o = [r for r in omp_s if r["Size"] == s]
    m8 = [r for r in mpi_s if r["Size"] == s and r["Processes"] == "8"][0]
    seq_t.append(float(o[0]["Seq_Algorithm_s"]))
    omp_t.append(min(float(r["OMP_Algorithm_s"]) for r in o))
    mpi_c.append(float(m8["MPI_Algorithm_ComputeOnly_s"]))
    mpi_w.append(float(m8["MPI_Algorithm_WithComm_s"]))
ax.plot(mp, seq_t, marker="o", color="#444444", linewidth=2, label="Sequential")
ax.plot(mp, omp_t, marker="s", color="#1d5fa8", linewidth=2, label="OpenMP (best thread count)")
ax.plot(mp, mpi_c, marker="^", color="#d9822b", linewidth=2, label="MPI P=8, compute only")
ax.plot(mp, mpi_w, marker="^", color="#d9822b", linewidth=1.5, linestyle=":",
        label="MPI P=8, incl. communication")
ax.legend(frameon=False)
save(fig, ax, "time_vs_frame_size.png", "Frame size (megapixels)", "Algorithm time (s)",
     "Algorithm time vs frame size (highway, 600 frames)", mp)
