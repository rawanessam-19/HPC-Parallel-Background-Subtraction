param(
    [int[]]$Processes = @(1, 2, 4, 8),
    [string]$Exe = ".\main_mpi.exe",
    [string[]]$ExtraArgs = @(),
    [switch]$KeepOldResults
)

if (-not $KeepOldResults) {
    Remove-Item -ErrorAction SilentlyContinue `
        "results\mpi_process_scaling_and_performance_analysis.csv", `
        "results\sequential_mpi_pixel_comparison.csv"
}

$failed = @()

foreach ($p in $Processes) {
    Write-Host "`n=== mpiexec -n $p ===" -ForegroundColor Cyan
    & mpiexec -n $p $Exe @ExtraArgs

    if ($LASTEXITCODE -ne 0) {
        $failed += $p
    }
}

if ($failed.Count -gt 0) {
    Write-Warning "Checks failed or errors for process counts: $($failed -join ', ')"
    exit 1
}

Write-Host "`nAll process counts finished. Results are in the results\ folder." -ForegroundColor Green
