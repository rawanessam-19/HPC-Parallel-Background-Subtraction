# run_size_tests.ps1
# Input-size scaling tests for main.exe (Sequential vs OpenMP) and
# main_mpi.exe (Sequential vs MPI), WITHOUT changing the project's source.
#
# How it works:
#   1. Makes resized copies of the first N frames of each sequence
#      (320x240 ... 1920x1080) under  <TestRoot>\inputs\<size>\<seq>\input\
#   2. For each size, runs the programs from  <TestRoot>\runs\<size>\
#      so that their "output\" and "results\" folders are created THERE.
#      The project's own results\ CSVs are never overwritten. The programs
#      are pointed at the resized data with their existing --dataset option.
#   3. Merges every size's CSV into  <TestRoot>\summary\
#
# By default everything goes into <project>\output\size-tests, which the
# project's .gitignore already ignores, so git stays clean.
#
# Run in the same PowerShell window where main.exe already works
# (OpenCV / MSYS2 / MS-MPI folders on PATH), for example:
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_size_tests.ps1 -Step resize
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_size_tests.ps1 -Step openmp
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_size_tests.ps1 -Step mpi
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_size_tests.ps1 -Step summary

param(
    [ValidateSet("resize", "openmp", "mpi", "summary", "all")]
    [string]$Step = "all",

    # Folder that holds the ORIGINAL CDnet sequences (<seq>\input\*.jpg). Only read.
    # Default: <project>\datasets\baseline
    [string]$DatasetRoot = "",

    # The project folder. Default: the parent of this script's folder.
    [string]$ProjectDir = "",

    # Everything this script creates goes here.
    # Default: <project>\output\size-tests
    [string]$TestRoot = "",

    # Default: <TestRoot>\bin\main.exe and main_mpi.exe
    [string]$MainExe = "",
    [string]$MpiExe  = "",

    [string[]]$Sequences = @("highway"),

    # "native" = original resolution (same frame count as the others).
    [string[]]$Sizes = @("320x240", "640x480", "1280x720", "1920x1080"),

    # Frames taken from the start of each sequence (same for every size).
    [int]$MaxFrames = 600,

    [string[]]$Threads   = @(1, 2, 4, 6, 8, 10, 12, 16),
    [string[]]$Processes = @(1, 2, 4, 7, 8),
    [int]$Reps = 10
)

$ErrorActionPreference = "Stop"

# "powershell -File" passes "a,b,c" as ONE string; split it so lists work
# whichever way the script is started.
function Split-List($items) { return @($items | ForEach-Object { "$_".Split(",") } | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }) }
$Sequences = Split-List $Sequences
$Sizes     = Split-List $Sizes
$Threads   = @(Split-List $Threads   | ForEach-Object { [int]$_ })
$Processes = @(Split-List $Processes | ForEach-Object { [int]$_ })

if ($ProjectDir -eq "")  { $ProjectDir  = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path }
if ($DatasetRoot -eq "") { $DatasetRoot = Join-Path $ProjectDir "datasets\baseline" }
if ($TestRoot -eq "") { $TestRoot = Join-Path $ProjectDir "output\size-tests" }
if ($MainExe  -eq "") { $MainExe  = Join-Path $TestRoot "bin\main.exe" }
if ($MpiExe   -eq "") { $MpiExe   = Join-Path $TestRoot "bin\main_mpi.exe" }

# ---------------------------------------------------------------
# Inside the project, only the git-ignored output\ folder is used,
# so src\, results\ etc. are never touched.
# ---------------------------------------------------------------
function Get-FullDir([string]$p) {
    return ([System.IO.Path]::GetFullPath($p)).TrimEnd('\') + '\'
}

$projFull = Get-FullDir $ProjectDir
$testFull = Get-FullDir $TestRoot

$okFull   = Get-FullDir (Join-Path $ProjectDir "output")

if ($testFull.StartsWith($projFull, [System.StringComparison]::OrdinalIgnoreCase) -and
    -not $testFull.StartsWith($okFull, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "TestRoot ($TestRoot) is inside the project but not under output\. Use output\size-tests."
}

$inputsRoot  = Join-Path $TestRoot "inputs"
$runsRoot    = Join-Path $TestRoot "runs"
$summaryRoot = Join-Path $TestRoot "summary"
$logsRoot    = Join-Path $TestRoot "logs"

New-Item -ItemType Directory -Force $inputsRoot, $runsRoot, $summaryRoot, $logsRoot | Out-Null

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
foreach ($size in $Sizes) {
    if ($size -ne "native" -and $size -notmatch '^\d+x\d+$') { throw "Bad size '$size' (use native or WIDTHxHEIGHT)" }
}

Start-Transcript -Path (Join-Path $logsRoot "log_${Step}_$stamp.txt") | Out-Null

# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
function Get-SourceFrames([string]$folder, [int]$count) {
    if (-not (Test-Path $folder)) { throw "Input folder not found: $folder" }
    # Same order as the C++ loader (sorted by file name).
    return Get-ChildItem -Path $folder -File |
        Where-Object { $_.Extension -match '^\.(jpg|jpeg|png|bmp)$' } |
        Sort-Object Name |
        Select-Object -First $count
}

function Resize-Sequence([string]$src, [string]$dst, [string]$size, [int]$count) {
    $files = @(Get-SourceFrames $src $count)
    if ($files.Count -eq 0) { throw "No frames in $src" }

    # Skip if this size was already made with the same number of frames.
    if (Test-Path $dst) {
        $have = @(Get-ChildItem -Path $dst -File).Count
        if ($have -eq $files.Count) {
            Write-Host "  already done ($have frames), skipping"
            return
        }
        Remove-Item -Recurse -Force $dst   # inside TestRoot only
    }
    New-Item -ItemType Directory -Force $dst | Out-Null

    if ($size -eq "native") {
        foreach ($f in $files) { Copy-Item $f.FullName (Join-Path $dst $f.Name) }
        Write-Host "  copied $($files.Count) frames at native size"
        return
    }

    $parts = $size.ToLower().Split('x')
    $w = [int]$parts[0]
    $h = [int]$parts[1]

    $attr = New-Object System.Drawing.Imaging.ImageAttributes
    $attr.SetWrapMode([System.Drawing.Drawing2D.WrapMode]::TileFlipXY)   # clean borders

    $i = 0
    foreach ($f in $files) {
        $img = [System.Drawing.Image]::FromFile($f.FullName)
        try {
            $bmp = New-Object System.Drawing.Bitmap($w, $h)
            $g = [System.Drawing.Graphics]::FromImage($bmp)
            $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
            $g.PixelOffsetMode   = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
            $rect = New-Object System.Drawing.Rectangle(0, 0, $w, $h)
            $g.DrawImage($img, $rect, 0, 0, $img.Width, $img.Height,
                         [System.Drawing.GraphicsUnit]::Pixel, $attr)
            $g.Dispose()
            # PNG = lossless, so no extra JPEG noise is added. The loader accepts .png.
            $bmp.Save((Join-Path $dst ($f.BaseName + ".png")),
                      [System.Drawing.Imaging.ImageFormat]::Png)
            $bmp.Dispose()
        }
        finally {
            $img.Dispose()
        }
        $i++
        if ($i % 50 -eq 0) { Write-Host "  $i / $($files.Count)" }
    }
    $attr.Dispose()
    Write-Host "  wrote $($files.Count) frames at ${w}x${h}"
}

function Assert-Exe([string]$path) {
    if (-not (Test-Path $path)) { throw "Executable not found: $path (see step 1 of the plan)" }
    return (Resolve-Path $path).Path
}

# ---------------------------------------------------------------
# Step: resize
# ---------------------------------------------------------------
if ($Step -eq "resize" -or $Step -eq "all") {
    Add-Type -AssemblyName System.Drawing
    foreach ($size in $Sizes) {
        foreach ($seq in $Sequences) {
            Write-Host "`n[resize] $seq -> $size" -ForegroundColor Cyan
            Resize-Sequence (Join-Path $DatasetRoot "$seq\input") `
                            (Join-Path $inputsRoot "$size\$seq\input") $size $MaxFrames
        }
    }
}

$failed = @()

# ---------------------------------------------------------------
# Step: openmp (main.exe: Sequential vs OpenMP, all thread counts)
# ---------------------------------------------------------------
if ($Step -eq "openmp" -or $Step -eq "all") {
    $exe = Assert-Exe $MainExe
    foreach ($size in $Sizes) {
        $runDir = Join-Path $runsRoot $size
        New-Item -ItemType Directory -Force $runDir | Out-Null
        Write-Host "`n[openmp] size $size" -ForegroundColor Cyan
        Push-Location $runDir
        try {
            & $exe --dataset (Join-Path $inputsRoot $size) `
                   --sequences ($Sequences -join ",") `
                   --threads ($Threads -join ",") `
                   --reps $Reps
            if ($LASTEXITCODE -ne 0) { $failed += "openmp $size" }
        }
        finally { Pop-Location }
    }
}

# ---------------------------------------------------------------
# Step: mpi (main_mpi.exe: Sequential vs MPI, one launch per P)
# ---------------------------------------------------------------
if ($Step -eq "mpi" -or $Step -eq "all") {
    $exe = Assert-Exe $MpiExe
    foreach ($size in $Sizes) {
        $runDir = Join-Path $runsRoot $size
        New-Item -ItemType Directory -Force $runDir | Out-Null
        # main_mpi.exe APPENDS to its CSVs, so start this size fresh.
        Remove-Item -ErrorAction SilentlyContinue `
            (Join-Path $runDir "results\mpi_process_scaling_and_performance_analysis.csv"),
            (Join-Path $runDir "results\sequential_mpi_pixel_comparison.csv")
        Push-Location $runDir
        try {
            foreach ($p in $Processes) {
                Write-Host "`n[mpi] size $size, mpiexec -n $p" -ForegroundColor Cyan
                & mpiexec -n $p $exe --dataset (Join-Path $inputsRoot $size) `
                                     --sequences ($Sequences -join ",") `
                                     --reps $Reps
                if ($LASTEXITCODE -ne 0) { $failed += "mpi $size P=$p" }
            }
        }
        finally { Pop-Location }
    }
}

# ---------------------------------------------------------------
# Step: summary (merge all sizes into one CSV per program)
# ---------------------------------------------------------------
function Merge-Results([string]$csvName, [string]$outName, [string[]]$shortCols, [string]$shortName) {
    $rows = @()
    foreach ($size in $Sizes) {
        $csv = Join-Path $runsRoot "$size\results\$csvName"
        if (-not (Test-Path $csv)) { Write-Warning "missing: $csv"; continue }
        foreach ($r in (Import-Csv $csv)) {
            $r | Add-Member -NotePropertyName Size -NotePropertyValue $size -Force
            $rows += $r
        }
    }
    if ($rows.Count -eq 0) { return }
    $rows | Select-Object (@("Size") + ($rows[0].PSObject.Properties.Name | Where-Object { $_ -ne "Size" })) |
        Export-Csv -NoTypeInformation (Join-Path $summaryRoot $outName)
    $short = $rows | Select-Object $shortCols
    $short | Export-Csv -NoTypeInformation (Join-Path $summaryRoot $shortName)
    $short | Format-Table -AutoSize | Out-String -Width 250 | Write-Host
}

if ($Step -eq "summary" -or $Step -eq "all" -or $Step -eq "openmp" -or $Step -eq "mpi") {
    Write-Host "`n[summary]" -ForegroundColor Cyan
    if ($Step -ne "mpi") {
        Merge-Results "openmp_thread_scaling_and_performance_analysis.csv" `
            "openmp_all_sizes.csv" `
            @("Size", "Sequence", "Width", "Height", "Frames", "Threads",
              "Seq_Algorithm_s", "OMP_Algorithm_s", "Algorithm_Speedup",
              "Algorithm_Efficiency_Percent", "EndToEnd_Speedup", "Pixel_Identical") `
            "openmp_short.csv"
    }
    if ($Step -ne "openmp") {
        Merge-Results "mpi_process_scaling_and_performance_analysis.csv" `
            "mpi_all_sizes.csv" `
            @("Size", "Sequence", "Width", "Height", "Frames", "Processes",
              "Seq_Algorithm_s", "MPI_Algorithm_ComputeOnly_s", "MPI_Algorithm_WithComm_s",
              "ComputeOnly_Speedup", "WithComm_Speedup", "EndToEnd_Speedup", "Pixel_Identical") `
            "mpi_short.csv"
    }
    Write-Host "Summary CSVs are in $summaryRoot"
}

if ($failed.Count -gt 0) {
    Write-Warning ("Failed or checks not passed: " + ($failed -join "; "))
}

Stop-Transcript | Out-Null
if ($failed.Count -gt 0) { exit 1 }
