# ie-serve (OpenAI-compatible, http://127.0.0.1:8090/v1 by default) with Qwen4-35B-A3B
# (unsloth/Qwen4-35B-A3B-GGUF UD-Q2_K_XL, 2-shard split: Shard 1 in 16 GB VRAM,
# Shard 2 IQ4_NL engram/PLE host-mmap'd with 0 VRAM):
#   powershell -File engine\serve-qwen4-35b.ps1 [-Ctx 8192] [-Port 8090] [-Kv q8|f16] [-Chunk 128] [-DryRun]
param(
  [int]$Port = 8090,
  [int]$Ctx = 8192,
  [ValidateSet('q8', 'f16')][string]$Kv = 'q8',
  [int]$Chunk = 128,
  [ValidateSet('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')][string]$Effort = 'medium',
  [double]$DryMultiplier = 0.8,
  [string]$Name = 'qwen4-35b-a3b',
  [string]$Model,
  [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
$envScript = Join-Path $root 'scripts\env-rocm.ps1'
if (Test-Path -LiteralPath $envScript -PathType Leaf) { . $envScript | Out-Null }

$defModel = Join-Path $root 'models\Qwen4-35B-A3B\UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$modelPath = if ($Model) { $Model } else { $defModel }
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) { throw "missing $modelPath" }

Remove-Item Env:IE_KV_Q8, Env:IE_KV_Q4, Env:IE_KV_ROT -ErrorAction SilentlyContinue
if ($Kv -eq 'q8') { $env:IE_KV_Q8 = '1' }
if ([string]::IsNullOrEmpty($env:IE_KV_GROW))     { $env:IE_KV_GROW = '1' }
if ([string]::IsNullOrEmpty($env:IE_KV_CHUNK_MB)) { $env:IE_KV_CHUNK_MB = '2' }
if ([string]::IsNullOrEmpty($env:IE_KV_PREMAP))   { $env:IE_KV_PREMAP = '1024' }
if ([string]::IsNullOrEmpty($env:IE_SLAB_MB))     { $env:IE_SLAB_MB = '256' }

$inv = [Globalization.CultureInfo]::InvariantCulture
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
  '--draft', '0',
  '--think-temp', '0.6',
  '--temp', '0.7',
  '--top-k', '20',
  '--top-p', '0.95',
  '--effort', $Effort
)
if ($DryMultiplier -gt 0) {
  $serveArgs += @('--dry-multiplier', $dryStr, '--dry-base', '1.75', '--dry-allowed-length', '24')
}
$serveArgs += $pass

if ($DryRun) {
  Write-Output ("KV=$Kv IE_KV_Q8=$($env:IE_KV_Q8) SLAB=$($env:IE_SLAB_MB) | $exe " + ($serveArgs -join ' '))
  return
}
& $exe @serveArgs
exit $LASTEXITCODE
