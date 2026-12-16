# Finishes the existing .venv (Python 3.12.13, paddlepaddle-gpu 3.4.0 CUDA 12.9 already installed):
# installs paddleocr 3.8.0, runs Paddle's GPU self-check, freezes requirements.txt, writes results\setup.json.
# Does NOT reinstall or change paddlepaddle-gpu. Touches nothing outside this folder.
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path results | Out-Null
Start-Transcript -Path results\setup.log -Force | Out-Null
$t0 = Get-Date

$vpy = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) { throw ".venv not found - expected $vpy" }
$before = (& $vpy -m pip show paddlepaddle-gpu | Select-String "^Version").ToString()
Write-Host "Existing $before"

Write-Host "`n[1/3] Installing paddleocr 3.8.0 from PyPI"
& $vpy -m pip install paddleocr==3.8.0
if ($LASTEXITCODE -ne 0) { throw "paddleocr install failed" }
$after = (& $vpy -m pip show paddlepaddle-gpu | Select-String "^Version").ToString()
if ($after -ne $before) { Write-Warning "paddlepaddle-gpu changed: $before -> $after" }
$installMin = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)

Write-Host "`n[2/3] Paddle GPU self-check"
# PS 5.1 turns any native stderr line (e.g. Paddle's UserWarnings) into a terminating error under "Stop".
$ErrorActionPreference = "Continue"
$check = & $vpy -c @"
import json, time, paddle
ok = True
t = time.time()
try:
    paddle.utils.run_check()
except Exception as e:
    ok = False; print('run_check failed:', e)
info = {
  'paddle_version': paddle.__version__,
  'compiled_with_cuda': paddle.device.is_compiled_with_cuda(),
  'cuda_version': paddle.version.cuda(),
  'cudnn_version': paddle.version.cudnn(),
  'device': paddle.device.get_device(),
  'run_check_ok': ok,
  'run_check_seconds': round(time.time() - t, 1),
}
try:
    import paddleocr; info['paddleocr_import_ok'] = True; info['paddleocr_version'] = paddleocr.__version__
except Exception as e:
    info['paddleocr_import_ok'] = False; info['paddleocr_error'] = str(e)
print('JSON:' + json.dumps(info))
"@ 2>&1
$ErrorActionPreference = "Stop"
$check | ForEach-Object { Write-Host $_ }
$info = ($check | Where-Object { "$_" -like "JSON:*" } | Select-Object -Last 1)

Write-Host "`n[3/3] Freezing requirements.txt and measuring .venv size"
& $vpy -m pip freeze | Set-Content -Encoding utf8 requirements.txt
$venvGB = [math]::Round(((Get-ChildItem -Recurse -File .venv | Measure-Object Length -Sum).Sum) / 1GB, 2)

$out = [ordered]@{
  timestamp       = (Get-Date).ToString("s")
  python          = (& $vpy --version)
  paddle_gpu      = $after
  checks          = if ($info) { ("$info".Substring(5) | ConvertFrom-Json) } else { "self-check produced no output, see results\setup.log" }
  install_minutes = $installMin
  venv_size_gb    = $venvGB
}
$out | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 results\setup.json
$out | ConvertTo-Json -Depth 4
Write-Host "`nDone. Saved results\setup.json and results\setup.log"
Stop-Transcript | Out-Null
