#!/usr/bin/env bash
# Conda environment (CUDA torch, pip install -e .). Once per machine.
# Read: scripts/setup_env.sh. Run from anywhere; extra arguments go to the script it calls.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/setup_env.sh
