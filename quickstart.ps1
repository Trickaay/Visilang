#!/usr/bin/env pwsh
# VisiLang - quickstart (Windows / PowerShell)
# Runs the walkthroughs from a source checkout. Requires Python 3.10+.
# No install step is needed for the walkthroughs in this release.
$ErrorActionPreference = 'Stop'
Write-Host 'VisiLang - running the walkthroughs...'
python examples/run_walkthroughs.py
Write-Host 'Done. To run a VisiLang program directly, from packages/visilang-compiler/ run:'
Write-Host '  PYTHONPATH=src python -B -m relativity_kernel_dsl.visilang_tool run apps/calculator/calculator.vl'
