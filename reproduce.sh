#!/usr/bin/env bash
# Run every notebook in order and save the outputs in place.
set -euo pipefail
cd "$(dirname "$0")/notebooks"
for nb in 0*.ipynb; do
    echo "running $nb"
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "$nb"
done
echo "done; figures are in figures/"
