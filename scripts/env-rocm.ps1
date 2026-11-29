# Put the ROCm 10.1 user-space runtime on PATH for ie-serve / ie-run.
#
# Since ROCm 10 the HIP runtime (amdhip64_7.dll) ships in the core wheel
# (_rocm_sdk_core\bin); the libraries wheel holds hipBLAS/rocBLAS and their
# dependencies. hip.c loads amdhip64_7.dll by name, so both directories must be
# on PATH. Dot-source this before starting the server.
$lab = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$rocmBin = Join-Path $lab '.rocm-venv\Lib\site-packages\_rocm_sdk_libraries\bin'
$coreBin = Join-Path $lab '.rocm-venv\Lib\site-packages\_rocm_sdk_core\bin'

if (-not (Test-Path (Join-Path $rocmBin 'hipblas.dll'))) {
    throw "ROCm libraries not installed at $rocmBin (pip install rocm-sdk-core rocm-sdk-libraries rocm-sdk-device-gfx1201)"
}

foreach ($dir in @($coreBin, $rocmBin)) {
    if ((Test-Path $dir) -and (($env:PATH -split ';') -notcontains $dir)) { $env:PATH = "$dir;$env:PATH" }
}
# rocBLAS/hipBLASLt resolve their per-arch code objects from here
$env:ROCBLAS_TENSILE_LIBPATH   = Join-Path $rocmBin 'rocblas\library'
$env:HIPBLASLT_TENSILE_LIBPATH = Join-Path $rocmBin 'hipblaslt\library'
if (Test-Path (Join-Path $env:HIPBLASLT_TENSILE_LIBPATH 'gfx1201')) {
    $env:HIPBLASLT_TENSILE_LIBPATH = Join-Path $env:HIPBLASLT_TENSILE_LIBPATH 'gfx1201'
}
$env:HIP_PATH = $coreBin

# The engine opens HIP device 0. On a board whose first HIP device is the
# integrated GPU (for example a Ryzen iGPU next to the RX 9070 XT), pick the
# gfx1201 discrete device unless HIP_VISIBLE_DEVICES is already set.
if (-not $env:HIP_VISIBLE_DEVICES) {
    $hipInfo = Join-Path $coreBin 'hipInfo.exe'
    if (Test-Path $hipInfo) {
        $idx = -1; $integrated = ''; $pick = $null
        try {
            foreach ($line in @(& $hipInfo 2>$null)) {
                if ($line -match '^device#\s+(\d+)') { $idx = [int]$Matches[1] }
                elseif ($line -match '^isIntegrated:\s+(\d+)') { $integrated = $Matches[1] }
                elseif ($line -match '^gcnArchName:\s+(gfx\S+)') {
                    if ($null -eq $pick -and $Matches[1] -eq 'gfx1201' -and $integrated -eq '0') { $pick = $idx }
                }
            }
        } catch { }
        if ($null -ne $pick) {
            $env:HIP_VISIBLE_DEVICES = "$pick"
            Write-Host "[rocm] HIP_VISIBLE_DEVICES=$pick (discrete gfx1201)"
        }
    }
}

Write-Host "[rocm] $coreBin;$rocmBin"
