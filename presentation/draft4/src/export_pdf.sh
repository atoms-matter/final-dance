#!/bin/bash
# Prints the deck, every slide in its final state, to presentation/5709_draft4.pdf
D="$(cd "$(dirname "$0")/.." && pwd)"
google-chrome --headless=new --use-angle=gl --enable-unsafe-swiftshader --no-pdf-header-footer --virtual-time-budget=60000 --print-to-pdf="$D/../5709_draft4.pdf" "file://$D/index.html?export"
