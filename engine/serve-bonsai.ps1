# ie-serve (OpenAI-compatible, http://127.0.0.1:8090/v1 by default) with Ternary Bonsai 2.5 27B (prism-ml,
# Qwen3.8-27B base, ternary weights, Hadamard-folded: GGUF type Q2_0 plus the prism.hadamard metadata): separate
# launches, a q8 KV cache (IE_KV_Q8=1) that grows with the conversation, no speculative decoding (the plain Q2_0
# file has no MTP head). Needs ie_kernels.hsaco built with the Q2_0 and ie_hadq kernels.
#   pwsh -File engine\serve-bonsai.ps1
# The file is Ternary-Bonsai-2.5-27B-Q2_0.gguf in the repository's models folder; -Model serves another path.
# Sampling follows the model card: thinking requests run at temperature 1.0 with top-p 0.95 and top-k 20
# (--think-temp 1.0), requests without thinking at 0.7 (--temp 0.7). The engine has no presence penalty, so the card's
# presence-penalty values do not apply. -Kv q4 / f16: the 4-bit rotated or the f16 KV cache, as in serve-saluki.ps1.
# Other arguments go to ie-serve and win over these, e.g. -Port 8091 or --ctx 16384.
param([int]$Port = 8090, [int]$Ctx = 32768, [ValidateSet('q4', 'q8', 'f16')][string]$Kv = 'q8', [switch]$KvRot = $true,
  [string]$Name = 'bonsai', [string]$Model, [string]$Mmproj, [switch]$DryRun)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
. (Join-Path $root 'scripts\env-rocm.ps1') | Out-Null
$model = if ($Model) { $Model } else { Join-Path $root 'models\Ternary-Bonsai-2.5-27B-Q2_0.gguf' }
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) { throw "missing $model" }
$mmprojArgs = @()
if ($Mmproj) {
  if (-not (Test-Path -LiteralPath $Mmproj -PathType Leaf)) { throw "missing $Mmproj" }
  $mmprojArgs = @('--mmproj', $Mmproj)
}
Remove-Item Env:IE_KV_Q8, Env:IE_KV_Q4, Env:IE_KV_ROT -ErrorAction SilentlyContinue
if ($Kv -eq 'q8') { $env:IE_KV_Q8 = '1' } elseif ($Kv -eq 'q4') { $env:IE_KV_Q4 = '1'; if ($KvRot) { $env:IE_KV_ROT = '1' } }
$pass = @(foreach ($x in $args) { if ($x -is [array]) { $x -join ',' } else { "$x" } })
$exe = Join-Path $here 'build\ie-serve.exe'
$serveArgs = @($model, '--backend', 'gpu', '--hsaco', (Join-Path $here 'build\ie_kernels.hsaco'),
  '--draft', '0', '--port', $Port, '--ctx', $Ctx, '--name', $Name,
  '--think-temp', '1.0', '--temp', '0.7', '--top-k', '20', '--top-p', '0.95') + $mmprojArgs + $pass
if ($DryRun) { Write-Output ("$exe " + ($serveArgs -join ' ')); return }
& $exe @serveArgs
exit $LASTEXITCODE
