param(
    [ValidateSet("resize", "openmp", "mpi", "summary", "all")]
    [string]$Step = "all",

    [string]$DatasetRoot = "",

    [string]$ProjectDir = "",

    [string]$TestRoot = "",

    [string]$MainExe = "",
    [string]$MpiExe  = "",

    [string[]]$Sequences = @("highway"),

    [string[]]$Sizes = @("320x240", "640x480", "1280x720", "1920x1080"),

    [int]$MaxFrames = 600,

    [string[]]$Threads   = @(1, 2, 4, 6, 8, 10, 12, 16),
    [string[]]$Processes = @(1, 2, 4, 7, 8),
    [int]$Reps = 10
)

$ErrorActionPreference = "Stop"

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

function Get-SourceFrames([string]$folder, [int]$count) {
    if (-not (Test-Path $folder)) { throw "Input folder not found: $folder" }
    return Get-ChildItem -Path $folder -File |
        Where-Object { $_.Extension -match '^\.(jpg|jpeg|png|bmp)$' } |
        Sort-Object Name |
        Select-Object -First $count
}

function Resize-Sequence([string]$src, [string]$dst, [string]$size, [int]$count) {
    $files = @(Get-SourceFrames $src $count)
    if ($files.Count -eq 0) { throw "No frames in $src" }

    if (Test-Path $dst) {
        $have = @(Get-ChildItem -Path $dst -File).Count
        if ($have -eq $files.Count) {
            Write-Host "  already done ($have frames), skipping"
            return
        }
        Remove-Item -Recurse -Force $dst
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
    $attr.SetWrapMode([System.Drawing.Drawing2D.WrapMode]::TileFlipXY)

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

if ($Step -eq "mpi" -or $Step -eq "all") {
    $exe = Assert-Exe $MpiExe
    foreach ($size in $Sizes) {
        $runDir = Join-Path $runsRoot $size
        New-Item -ItemType Directory -Force $runDir | Out-Null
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
