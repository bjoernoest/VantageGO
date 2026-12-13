#!/usr/bin/env bash
# Stand-in for sbatch (used by --dry-run and the tests): records the call and prints an increasing job id.
state=${FAKE_SBATCH_STATE:-/tmp/gobp_fake_sbatch_counter}
n=$(cat "$state" 2>/dev/null || echo 1000); n=$((n+1)); echo "$n" > "$state"
echo "[job $n] sbatch $*" >> "${FAKE_SBATCH_LOG:-/dev/stderr}"
echo "$n"
