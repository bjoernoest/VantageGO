#!/usr/bin/env bash
# Show the pipeline jobs of a run: scripts/slurm/status.sh [run_id] [log_lines]   (default: the latest run, 5 lines per job log)
#   LINES=40 scripts/slurm/status.sh     is the same as the second argument; a log_lines of 0 prints the logs in full
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
# the latest run = the newest logs/<run>/ that has a jobs.tsv (logs/ also holds files such as check_env_<job>.out)
latest() { ls -1td logs/*/ 2>/dev/null | while read -r d; do [ -f "$d/jobs.tsv" ] && { basename "$d"; break; }; done; }
run=${1:-$(latest)}; LINES=${2:-${LINES:-5}}
if [ -z "$run" ] || [ ! -f "logs/$run/jobs.tsv" ]; then
  echo "no submitted run found${1:+ for '$1'} (no logs/<run>/jobs.tsv)."
  echo "runs with a job table:"; ls -1td logs/*/ 2>/dev/null | while read -r d; do [ -f "$d/jobs.tsv" ] && echo "  $(basename "$d")"; done
  echo "if the submission printed an error, nothing was submitted: rerun it and check its output."
  exit 1
fi
echo "run: $run"; column -t -s$'\t' "logs/$run/jobs.tsv"
ids=$(cut -f2 "logs/$run/jobs.tsv" | tail -n +2 | paste -sd, -)
if command -v squeue >/dev/null && [ -n "$ids" ]; then echo; squeue -j "$ids" -o "%.12i %.22j %.9T %.10M %.6D %R" 2>/dev/null; fi
if command -v sacct >/dev/null && [ -n "$ids" ]; then echo; sacct -j "$ids" --format=JobID%16,JobName%22,State,Elapsed,ExitCode -X 2>/dev/null | head -200; fi
echo; echo "job logs (last $LINES lines each; scripts/slurm/status.sh $run N for more, 0 = everything):"
for f in $(ls -1tr logs/$run/*.out 2>/dev/null); do
  echo "== $f"; if [ "$LINES" = 0 ]; then cat "$f"; else tail -n "$LINES" "$f"; fi
done
