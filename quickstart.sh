#!/usr/bin/env bash
# VisiLang - quickstart (macOS / Linux)
# Runs the walkthroughs from a source checkout. Requires Python 3.10+.
# No install step is needed for the walkthroughs in this release.
set -euo pipefail
echo 'VisiLang - running the walkthroughs...'
python3 examples/run_walkthroughs.py
echo 'Done. To run a VisiLang program directly, from packages/visilang-compiler/ run:'
echo '  PYTHONPATH=src python3 -B -m relativity_kernel_dsl.visilang_tool run apps/calculator/calculator.vl'
