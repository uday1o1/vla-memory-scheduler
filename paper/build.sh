#!/bin/bash
# Rebuilds the paper from data/: numbers, figures, PDF, then the checks.
#   paper/build.sh            draft build
#   paper/build.sh --final    also refuses unfinished work
set -euo pipefail
cd "$(dirname "$0")"
python3 make_numbers.py > /dev/null
python3 ../experiments/characterize/plot.py
python3 ../experiments/placement/plot.py
python3 ../experiments/trace/plot.py > /dev/null
tectonic -X compile main.tex
python3 check_paper.py "$@"
python3 check_readme.py "$@"
