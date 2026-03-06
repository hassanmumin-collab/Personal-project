"""
Somalia Rangeland Restoration Campaign — Master Runner
=======================================================
Runs all four analysis tasks in sequence.
Usage:
    python run_all.py
or run individual task files directly.
"""

import subprocess
import sys
import os
import shutil

# Detect appropriate Python executable
# On systems where 'python' is not in PATH, use the conda runner
_conda = shutil.which("conda") or r"C:\Users\hasan\miniforge3\Scripts\conda.exe"
_conda_prefix = r"C:\Users\hasan\miniforge3"
PYTHON_CMD = [_conda, "run", "-p", _conda_prefix, "python"]

tasks = [
    ("Task 1: Somalia Economy Analysis",         "task1_somalia_economy.py"),
    ("Task 2: Drought Events & Impact",           "task2_drought_impacts.py"),
    ("Task 3: Deforestation Analysis 1991–2023",  "task3_deforestation.py"),
    ("Task 4: Halfmoon Campaign Model",           "task4_halfmoon_campaign.py"),
]

print("=" * 70)
print("  SOMALIA RANGELAND RESTORATION — CAMPAIGN ANALYSIS")
print("  Running all tasks...")
print("=" * 70)

for title, script in tasks:
    print(f"\n{'━'*70}")
    print(f"  ▶  {title}")
    print(f"{'━'*70}\n")
    result = subprocess.run(PYTHON_CMD + [script], capture_output=False)
    if result.returncode != 0:
        print(f"[ERROR] {script} exited with code {result.returncode}")
        sys.exit(1)

print("\n" + "=" * 70)
print("  ALL TASKS COMPLETE")
print("  Outputs: ./outputs/   Figures: ./figures/")
print("=" * 70)
