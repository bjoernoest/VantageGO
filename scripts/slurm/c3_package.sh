#!/usr/bin/env bash
# Writes reports/C3_package.md: what to review at checkpoint C3 before the test set is unlocked.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
cd "$ROOT"
out=reports/C3_package.md
{
  echo "# Checkpoint C3 package"
  echo
  echo "Generated $(date -Is). The pipeline stops here: the test split has NOT been read."
  echo
  echo "## Review"
  for f in reports/M5_baselines.md reports/M6_main.md reports/M7_val_analysis.md reports/T7_scorecard.tsv \
           reports/M6_main_dev.md reports/M7_val_analysis_dev.md; do
    [ -f "$f" ] && echo "- \`$f\`"
  done
  echo "- figures and tables: \`paper/figures\`, \`paper/tables\` (provenance sidecars next to each file)"
  echo
  echo "## Frozen configurations (M7.3)"
  for f in reports/frozen_configs.tsv reports/frozen_configs_dev.tsv; do
    if [ -f "$f" ]; then echo; echo "\`$f\`:"; echo '```'; cat "$f"; echo '```'; fi
  done
  echo
  echo "## To approve and run the test phase"
  echo '```bash'
  echo "scripts/slurm/submit_final.sh --approve-test-unlock"
  echo '```'
} > "$out"
echo "wrote $out"
