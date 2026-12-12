#!/bin/bash
# Prints the deck, every slide in its final state, to ../presentation/5709_endterm_presentation.pdf
# Needs a Chromium-family browser: set CHROME, or it tries Google Chrome (macOS), google-chrome, chromium.
D="$(cd "$(dirname "$0")/.." && pwd)"; mkdir -p "$D/../presentation"
for c in "$CHROME" "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" google-chrome chromium chromium-browser; do [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 && C="$c" && break; done
"${C:?no Chrome found; set CHROME=/path/to/chrome}" --headless=new --use-angle=gl --enable-unsafe-swiftshader --no-pdf-header-footer --virtual-time-budget=60000 --print-to-pdf="$D/../presentation/5709_endterm_presentation.pdf" "file://$D/index.html?export"
