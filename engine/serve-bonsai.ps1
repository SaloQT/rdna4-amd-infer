# ie-serve (OpenAI-compatible, http://127.0.0.1:8090/v1 by default) with PrismML Ternary Bonsai 2.5 27B
# (Qwen3.8-27B ternary base, Q2_0 + Hadamard block 1024 + Q4_0 MTP speculative decoding + GPU Vision):
#   pwsh -File engine\serve-bonsai.ps1 [-Ctx 262144] [-Port 8090] [-Draft 7] [-Kv q8|q4|f16] [-NoVision] [-DryRun]
# Defaults on RX 9070 XT (16 GB VRAM):
#   - Model: models\Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf (falls back to plain Q2_0.gguf with --draft 0 if absent)
#   - Vision: models\Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf (unless -NoVision or -Mmproj off)
#   - 256K context (-Ctx 262144) with dynamic 2 MiB VMM q8 KV growth (IE_KV_Q8=1, IE_KV_GROW=1, IE_KV_CHUNK_MB=2)
#   - Zero-copy 96K CJK+ASCII Q2_0 draft head + 8 RDNA4 Saluki Q2_0/HADQ kernels + DXGI local VRAM reservation
param(
  [int]$Port = 8090,
  [int]$Ctx = 262144,
  [ValidateSet('q4', 'q8', 'f16')][string]$Kv = 'q8',
  [switch]$KvRot = $true,
  [int]$Chunk = 128,
  [int]$Draft = 7,
  [double]$DraftPmin = 0.42,
  [ValidateSet('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')][string]$Effort = 'medium',
  [double]$DryMultiplier = 0,
  [AllowEmptyString()][string]$Mmproj = '',
  [switch]$NoVision,
  [string]$Name = 'bonsai-256k',
  [string]$Model,
  [string]$DiskCache,
  [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
. (Join-Path $root 'scripts\env-rocm.ps1') | Out-Null

$mtpModel = Join-Path $root 'models\Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf'
$plainModel = Join-Path $root 'models\Ternary-Bonsai-2.5-27B-Q2_0.gguf'
$modelPath = if ($Model) {
  $Model
} elseif (Test-Path -LiteralPath $mtpModel -PathType Leaf) {
  $mtpModel
} else {
  $plainModel
}
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) { throw "missing $modelPath" }
if (-not $PSBoundParameters.ContainsKey('Draft') -and ($modelPath -eq $plainModel)) {
  $Draft = 0
}

$defMmproj = Join-Path $root 'models\Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf'
$mmprojPath = ''
if ($NoVision) {
  $mmprojPath = ''
} elseif ($PSBoundParameters.ContainsKey('Mmproj')) {
  if ([string]::IsNullOrEmpty($Mmproj) -or $Mmproj -eq 'none' -or $Mmproj -eq 'off') {
    $mmprojPath = ''
  } else {
    $mmprojPath = $Mmproj
    if (-not (Test-Path -LiteralPath $mmprojPath -PathType Leaf)) { throw "missing mmproj $mmprojPath" }
  }
} elseif (Test-Path -LiteralPath $defMmproj -PathType Leaf) {
  $mmprojPath = $defMmproj
}

if ($DiskCache) {
  New-Item -ItemType Directory -Force $DiskCache | Out-Null
  $env:IE_DISK_CACHE = (Resolve-Path -LiteralPath $DiskCache).Path
}

Remove-Item Env:IE_KV_Q8, Env:IE_KV_Q4, Env:IE_KV_ROT, Env:IE_MTP_Q8, Env:IE_FLUSH_EVERY -ErrorAction SilentlyContinue
if ($Kv -eq 'q8') {
  $env:IE_KV_Q8 = '1'
} elseif ($Kv -eq 'q4') {
  $env:IE_KV_Q4 = '1'
  if ($KvRot) { $env:IE_KV_ROT = '1' }
}
if ([string]::IsNullOrEmpty($env:IE_KV_GROW))     { $env:IE_KV_GROW = '1' }
if ([string]::IsNullOrEmpty($env:IE_KV_CHUNK_MB)) { $env:IE_KV_CHUNK_MB = '2' }
if ([string]::IsNullOrEmpty($env:IE_KV_PREMAP))   { $env:IE_KV_PREMAP = '1024' }
if ([string]::IsNullOrEmpty($env:IE_SLAB_MB))     { $env:IE_SLAB_MB = '256' }

$inv = [Globalization.CultureInfo]::InvariantCulture
$pminStr = $DraftPmin.ToString($inv)
$dryStr = $DryMultiplier.ToString($inv)
$pass = @(foreach ($x in $args) { if ($x -is [array]) { $x -join ',' } else { "$x" } })
$exe = Join-Path $here 'build\ie-serve.exe'
$hsaco = Join-Path $here 'build\ie_kernels.hsaco'
foreach ($f in @($exe, $hsaco)) {
  if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { throw "missing $f" }
}

$serveArgs = @(
  $modelPath,
  '--backend', 'gpu',
  '--hsaco', $hsaco,
  '--port', "$Port",
  '--ctx', "$Ctx",
  '--chunk', "$Chunk",
  '--name', $Name,
  '--draft', "$Draft",
  '--draft-pmin', $pminStr,
  '--think-temp', '1.0',
  '--temp', '0.7',
  '--top-k', '20',
  '--top-p', '0.95',
  '--effort', $Effort
)
if ($DryMultiplier -gt 0) {
  $serveArgs += @('--dry-multiplier', $dryStr, '--dry-base', '1.75', '--dry-allowed-length', '24')
}
if ($mmprojPath) {
  $serveArgs += @('--mmproj', $mmprojPath)
}
$serveArgs += $pass

if ($DryRun) {
  Write-Output ("KV=$Kv IE_KV_Q8=$($env:IE_KV_Q8) SLAB=$($env:IE_SLAB_MB) | $exe " + ($serveArgs -join ' '))
  return
}
& $exe @serveArgs
exit $LASTEXITCODE
