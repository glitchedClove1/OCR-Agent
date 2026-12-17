# Start (or restart) the Ollama server, using Ollama's default model folder, with optional memory-saving settings.
#   .\scripts\start_ollama.ps1                 # plain
#   .\scripts\start_ollama.ps1 -Fast           # flash attention + 8-bit KV cache
#   .\scripts\start_ollama.ps1 -Stop           # stop the server and its model runner (frees the GPU)
param([switch]$Fast, [switch]$Stop)

Get-Process ollama*, llama-server -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep 2
if ($Stop) { "Ollama stopped"; return }

$env:OLLAMA_MODELS = Join-Path $env:USERPROFILE ".ollama\models"   # Ollama's default folder, for any user
if ($Fast) { $env:OLLAMA_FLASH_ATTENTION = "1"; $env:OLLAMA_KV_CACHE_TYPE = "q8_0" }
else { Remove-Item Env:OLLAMA_FLASH_ATTENTION, Env:OLLAMA_KV_CACHE_TYPE -ErrorAction SilentlyContinue }

$log = Join-Path $env:TEMP "ollama_serve.log"
Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" -ArgumentList serve -WindowStyle Hidden -RedirectStandardError $log
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep 1
    try { Invoke-RestMethod http://127.0.0.1:11434/api/tags -TimeoutSec 3 | Out-Null; "Ollama up (fast=$Fast), log: $log"; return } catch {}
}
"Ollama did not start; see $log"
