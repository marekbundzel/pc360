<#
.SYNOPSIS
  Installs everything pc360 needs on Windows 11 x64 (Nvidia GPU recommended). Every download is explained and
  confirmed before it runs. Everything goes into ~/Tools (no admin rights, nothing on PATH), except FFmpeg (winget).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File setup.ps1 -CheckOnly    # report what is there, change nothing
  powershell -ExecutionPolicy Bypass -File setup.ps1                # install what is missing, asking each time
  powershell -ExecutionPolicy Bypass -File setup.ps1 -WithTorch     # also PyTorch (person masks, fly-through videos)
  powershell -ExecutionPolicy Bypass -File setup.ps1 -NoCuda        # CPU-only COLMAP (e.g. Windows Sandbox; no dense)

  What it installs (all free / open source):
    Miniforge (BSD-3)  ~/Tools/miniforge3     conda, from github.com/conda-forge/miniforge
    conda env "pc360"  from environment.yml   Python 3.11, NumPy, OpenCV, Open3D, telemetry-parser
    PyTorch (BSD-3)    optional, -WithTorch   + Mask R-CNN v2 COCO weights (BSD-3) on first use
    COLMAP (BSD-3)     ~/Tools/colmap         CUDA build from github.com/colmap/colmap releases
    vocabulary tree    ~/Tools/colmap/vocab   for cross-video matching, from the COLMAP releases
    FFmpeg (GPL)       winget Gyan.FFmpeg     frame extraction and video encoding
#>
param(
    [switch]$CheckOnly,
    [switch]$Yes,
    [switch]$WithTorch,
    [switch]$NoCuda,
    [string]$ColmapTag = "4.2.1",
    [string]$Tools = (Join-Path $HOME "Tools")
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is very slow with the progress bar in PS 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Repo = Split-Path -Parent $MyInvocation.MyCommand.Path
$Conda = Join-Path $Tools "miniforge3\Scripts\conda.exe"
$EnvDir = Join-Path $Tools "miniforge3\envs\pc360"
$EnvPy = Join-Path $EnvDir "python.exe"
$ColmapExe = Join-Path $Tools "colmap\bin\colmap.exe"
$VocabName = "vocab_tree_faiss_flickr100K_words256K.bin"
$Vocab = Join-Path $Tools "colmap\vocab\$VocabName"

function Write-Step($msg) { Write-Host ""; Write-Host "== $msg" -ForegroundColor Cyan }
function Confirm-Step($what) {
    if ($CheckOnly) { Write-Host "   (check only: not installing)"; return $false }
    Write-Host "   $what"
    if ($Yes) { return $true }
    $r = Read-Host "   Go ahead? [y/N]"
    return ($r -eq "y" -or $r -eq "Y")
}
function Get-ReleaseAsset($pattern, $tag) {
    # Finds a release asset by name pattern: in the given tag first, then in the newest releases.
    $h = @{ "User-Agent" = "pc360-setup" }
    $rels = @()
    if ($tag) { try { $rels += Invoke-RestMethod -Headers $h "https://api.github.com/repos/colmap/colmap/releases/tags/$tag" } catch {} }
    $rels += Invoke-RestMethod -Headers $h "https://api.github.com/repos/colmap/colmap/releases?per_page=100"
    foreach ($r in $rels) { foreach ($as in $r.assets) { if ($as.name -match $pattern) { return $as } } }
    return $null
}

New-Item -ItemType Directory -Force $Tools | Out-Null
$status = [ordered]@{}

# 1. GPU ---------------------------------------------------------------------------------------------------------
Write-Step "Nvidia GPU"
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) { & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; $status.gpu = "ok" }
else { Write-Host "   nvidia-smi not found: sparse models run on CPU (slow), dense clouds need CUDA."; $status.gpu = "none" }

# 2. Miniforge ---------------------------------------------------------------------------------------------------
Write-Step "Miniforge (conda) in $Tools\miniforge3"
if (Test-Path $Conda) { Write-Host "   found"; $status.miniforge = "ok" }
elseif (Confirm-Step "Download Miniforge3-Windows-x86_64.exe (~90 MB) from github.com/conda-forge/miniforge and install it for this user only (not added to PATH).") {
    $exe = Join-Path $env:TEMP "Miniforge3-Windows-x86_64.exe"
    Invoke-WebRequest "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe" -OutFile $exe
    Start-Process $exe -Wait -ArgumentList "/S", "/InstallationType=JustMe", "/RegisterPython=0", "/AddToPath=0", "/D=$Tools\miniforge3"
    $status.miniforge = $(if (Test-Path $Conda) { "installed" } else { "FAILED" })
} else { $status.miniforge = "missing" }

# 3. conda environment -------------------------------------------------------------------------------------------
Write-Step "conda environment pc360 (environment.yml)"
if (Test-Path $EnvPy) { Write-Host "   found: $EnvPy"; $status.env = "ok" }
elseif (-not (Test-Path $Conda)) { Write-Host "   needs Miniforge first"; $status.env = "missing" }
elseif (Confirm-Step "Create the env from environment.yml (Python 3.11, NumPy, OpenCV, Open3D, telemetry-parser; ~1.5 GB download).") {
    # -p, not -n: for a just-me install conda may put a named env in ~/.conda/envs
    & $Conda env create -p $EnvDir -f (Join-Path $Repo "environment.yml")
    $status.env = $(if (Test-Path $EnvPy) { "installed" } else { "FAILED" })
} else { $status.env = "missing" }

if ($WithTorch -or $CheckOnly) {
    Write-Step "PyTorch (optional: person masks, fly-through videos)"
    $hasTorch = $false
    if (Test-Path $EnvPy) { & $EnvPy -c "import torch" 2>$null; $hasTorch = ($LASTEXITCODE -eq 0) }
    if ($hasTorch) { Write-Host "   found"; $status.torch = "ok" }
    elseif ($WithTorch -and (Test-Path $EnvPy) -and (Confirm-Step "Install pytorch 2.15.0 + torchvision 0.29.2 from conda-forge into pc360 (~3 GB, CUDA build if a GPU is present).")) {
        & $Conda install -y -p $EnvDir -c conda-forge --override-channels pytorch=2.15.0 torchvision=0.29.2
        $status.torch = "installed"
    } else { $status.torch = "not installed (optional)" }
}

# 4. COLMAP ------------------------------------------------------------------------------------------------------
Write-Step "COLMAP in $Tools\colmap"
if (Test-Path $ColmapExe) { & $ColmapExe -h 2>&1 | Select-Object -First 1; $status.colmap = "ok" }
else {
    $pat = $(if ($NoCuda) { "windows.*nocuda.*\.zip$" } else { "windows.*(?<!no)cuda.*\.zip$" })
    $asset = $null
    if (-not $CheckOnly) { $asset = Get-ReleaseAsset $pat $ColmapTag }
    if ($CheckOnly) { Write-Host "   missing"; $status.colmap = "missing" }
    elseif (-not $asset) { Write-Host "   no matching Windows build found; download one by hand from github.com/colmap/colmap/releases"; $status.colmap = "missing" }
    elseif (Confirm-Step ("Download {0} ({1:N0} MB) from github.com/colmap/colmap and unpack it to {2}\colmap." -f $asset.name, ($asset.size / 1MB), $Tools)) {
        $zip = Join-Path $env:TEMP $asset.name
        Invoke-WebRequest $asset.browser_download_url -OutFile $zip
        $tmp = Join-Path $env:TEMP "colmap_unpack"; if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
        Expand-Archive $zip -DestinationPath $tmp
        $bin = Get-ChildItem $tmp -Recurse -Filter colmap.exe | Select-Object -First 1
        $root = Split-Path -Parent $bin.Directory.FullName   # the folder that holds bin\colmap.exe
        New-Item -ItemType Directory -Force (Join-Path $Tools "colmap") | Out-Null
        Copy-Item -Recurse -Force (Join-Path $root "*") (Join-Path $Tools "colmap")
        $status.colmap = $(if (Test-Path $ColmapExe) { "installed" } else { "FAILED" })
    } else { $status.colmap = "missing" }
}

Write-Step "COLMAP vocabulary tree (cross-video matching)"
if (Test-Path $Vocab) { Write-Host "   found"; $status.vocab = "ok" }
elseif ($CheckOnly) { Write-Host "   missing"; $status.vocab = "missing" }
else {
    $asset = Get-ReleaseAsset ("^" + [regex]::Escape($VocabName) + "$") "3.11.1"   # the vocab trees ship with COLMAP 3.11.1
    if (-not $asset) { Write-Host "   not found in the COLMAP releases; see https://colmap.github.io/ (Vocabulary trees)"; $status.vocab = "missing" }
    elseif (Confirm-Step ("Download {0} ({1:N0} MB) from github.com/colmap/colmap." -f $asset.name, ($asset.size / 1MB))) {
        New-Item -ItemType Directory -Force (Split-Path -Parent $Vocab) | Out-Null
        Invoke-WebRequest $asset.browser_download_url -OutFile $Vocab
        $status.vocab = "installed"
    } else { $status.vocab = "missing" }
}

# 5. FFmpeg ------------------------------------------------------------------------------------------------------
Write-Step "FFmpeg"
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) { (& ffmpeg -version | Select-Object -First 1); $status.ffmpeg = "ok" }
elseif (-not (Get-Command winget -ErrorAction SilentlyContinue)) { Write-Host "   winget missing: install FFmpeg by hand (gyan.dev full build) and put it on PATH"; $status.ffmpeg = "missing" }
elseif (Confirm-Step "Install FFmpeg with 'winget install Gyan.FFmpeg' (~100 MB, adds ffmpeg to PATH; open a new terminal afterwards).") {
    winget install --id Gyan.FFmpeg -e --accept-source-agreements
    $status.ffmpeg = "installed (new terminal needed)"
} else { $status.ffmpeg = "missing" }

# 6. Smoke test --------------------------------------------------------------------------------------------------
Write-Step "Smoke test"
if ((Test-Path $EnvPy) -and -not $CheckOnly -and (Confirm-Step "Run the test suite (a few minutes; needs FFmpeg and COLMAP).")) {
    $env:PYTHONPATH = Join-Path $Repo "src"; $env:MKL_THREADING_LAYER = "TBB"
    if (Test-Path $ColmapExe) { $env:PC360_COLMAP = $ColmapExe }   # the COLMAP this script manages, not another one on PATH
    Push-Location $Repo; & $EnvPy -m pytest -q; $status.tests = $(if ($LASTEXITCODE -eq 0) { "passed" } else { "FAILED (exit $LASTEXITCODE)" }); Pop-Location
}

Write-Step "Summary"
$status.GetEnumerator() | ForEach-Object { "   {0,-10} {1}" -f $_.Key, $_.Value }
Write-Host ""
Write-Host "Python for pc360: $EnvPy   (set PYTHONPATH=<repo>\src; see docs\playbook.md)"
