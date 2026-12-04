#!/usr/bin/env bash
# Persist Ollama multi-model settings for the fly live mind (macOS app).
# - OLLAMA_MAX_LOADED_MODELS=2  keep llama3.2:3b + qwen2.5vl:7b resident
# - OLLAMA_KEEP_ALIVE=5m        server default unload timer
set -euo pipefail

MAX_LOADED="${OLLAMA_MAX_LOADED_MODELS:-2}"
KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-5m}"
PLIST="${HOME}/Library/LaunchAgents/com.flyproject.ollama-env.plist"

mkdir -p "$(dirname "$PLIST")"
cat >"$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.flyproject.ollama-env</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>-c</string>
    <string>launchctl setenv OLLAMA_MAX_LOADED_MODELS ${MAX_LOADED}; launchctl setenv OLLAMA_KEEP_ALIVE ${KEEP_ALIVE}</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
</dict>
</plist>
EOF

launchctl bootout "gui/$(id -u)/com.flyproject.ollama-env" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST" 2>/dev/null || launchctl load "$PLIST"
launchctl setenv OLLAMA_MAX_LOADED_MODELS "$MAX_LOADED"
launchctl setenv OLLAMA_KEEP_ALIVE "$KEEP_ALIVE"

echo "Set OLLAMA_MAX_LOADED_MODELS=$MAX_LOADED OLLAMA_KEEP_ALIVE=$KEEP_ALIVE"
echo "Restarting Ollama.app so the server picks up the env…"
osascript -e 'quit app "Ollama"' >/dev/null 2>&1 || true
sleep 1
open -a Ollama
sleep 2
echo "Done. Verify with: launchctl getenv OLLAMA_MAX_LOADED_MODELS"
