# Read-only environment check for the OCR agent project. Installs nothing.
# Run from the project folder:
#   powershell -ExecutionPolicy Bypass -File scripts\check_env.ps1
$root = Split-Path -Parent $PSScriptRoot
New-Item -ItemType Directory -Force -Path "$root\results" | Out-Null

function Run($cmd) {
    try { ((Invoke-Expression "$cmd 2>&1") | Out-String).Trim() } catch { "not found" }
}

$r = [ordered]@{}
$r.timestamp       = (Get-Date).ToString("s")
$r.python_default  = Run "python --version"
$r.python_launcher = Run "py -0p"
$r.gpu             = Run "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"
$r.cuda_driver     = (Run "nvidia-smi") -split "`n" | Select-String "CUDA Version" | ForEach-Object { $_.ToString().Trim() }
$r.nvcc            = Run "nvcc --version"
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$r.cpu             = "$($cpu.Name) ($($cpu.NumberOfCores) cores / $($cpu.NumberOfLogicalProcessors) threads)"
$r.ram_gb          = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$r.disk_free_gb    = [math]::Round((Get-Item $root).PSDrive.Free / 1GB, 1)
$r.ollama          = Run "ollama --version"
$r.ollama_models   = Run "ollama list"

$data = Join-Path $root "data\cord-v2"
$r.cord_present = Test-Path $data
if ($r.cord_present) {
    $r.cord_files = @(Get-ChildItem -Recurse $data -File | Where-Object { $_.FullName -notmatch "\\\.cache\\" } |
        ForEach-Object { "{0}  {1} MB" -f $_.FullName.Substring($data.Length), [math]::Round($_.Length / 1MB, 1) })
}

$r | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 "$root\results\env.json"
$r | Format-List
Write-Host "`nSaved to results\env.json"
