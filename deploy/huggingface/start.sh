#!/usr/bin/env bash
# Start Ollama, wait until it answers, then warm up (read every sample receipt) and serve the demo.
set -euo pipefail
ollama serve > /tmp/ollama.log 2>&1 &
for i in $(seq 1 60); do ollama list > /dev/null 2>&1 && break; sleep 1; done
echo "Ollama is up; warming up on the sample receipts (several minutes on CPU)..."
exec python -m ocr_agent demo --hosted --port 7860
