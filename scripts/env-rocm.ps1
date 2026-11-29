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
# IE_HIP_DEVICE=N (or HIP_VISIBLE_DEVICES=N) skips the detection.
if ($env:IE_HIP_DEVICE -and -not $env:HIP_VISIBLE_DEVICES) {
    $env:HIP_VISIBLE_DEVICES = $env:IE_HIP_DEVICE
    Write-Host "[rocm] HIP_VISIBLE_DEVICES=$($env:HIP_VISIBLE_DEVICES) (IE_HIP_DEVICE)"
} elseif (-not $env:HIP_VISIBLE_DEVICES) {
    $hipInfo = Join-Path $coreBin 'hipInfo.exe'
    if (Test-Path $hipInfo) {
        # hipInfo can transiently return nothing while a previous server is
        # still releasing the GPU, so retry; parse the device blocks instead
        # of assuming a field order.
        $devices = @()
        for ($try = 0; $try -lt 3 -and $devices.Count -eq 0; $try++) {
            if ($try) { Start-Sleep -Seconds 2 }
            $cur = $null
            $devices = @()
            try {
                foreach ($line in @(& $hipInfo 2>$null)) {
                    if ($line -match '^device#\s+(\d+)') {
                        if ($cur) { $devices += $cur }
                        $cur = [pscustomobject]@{ idx = [int]$Matches[1]; arch = ''; integrated = '' }
                    } elseif ($cur) {
                        if ($line -match '^isIntegrated:\s+(\d+)') { $cur.integrated = $Matches[1] }
                        elseif ($line -match '^gcnArchName:\s+(gfx\S+)') { $cur.arch = $Matches[1] }
                    }
                }
                if ($cur) { $devices += $cur }
            } catch { }
        }
        $pick = $devices | Where-Object { $_.arch -eq 'gfx1201' -and $_.integrated -eq '0' } | Select-Object -First 1
        if (-not $pick) { $pick = $devices | Where-Object { $_.arch -eq 'gfx1201' } | Select-Object -First 1 }
        if ($pick) {
            $env:HIP_VISIBLE_DEVICES = "$($pick.idx)"
            Write-Host "[rocm] HIP_VISIBLE_DEVICES=$($pick.idx) (discrete $($pick.arch))"
        } else {
            $seen = ($devices | ForEach-Object { "$($_.idx)=$($_.arch)" }) -join ', '
            Write-Warning "no gfx1201 HIP device found (seen: $seen); set IE_HIP_DEVICE=N to pick one"
        }
    }
}

Write-Host "[rocm] $coreBin;$rocmBin"
