#!/usr/bin/env bash
# HOST side of the DyCon v6 chain end (user 2026-12-12: "Tables + commit 3"). Waits for results_v6/.v6_ready (written by
# dycon6/scripts/chain_v6.sh in the container) and for commit 2 (results_v4/final_commit.log), then commits the v6 code,
# docs and tables-bearing files on the current branch and pushes (results_v6/ itself stays git-ignored, like
# results_v5/). Log: results_v6/v6_commit.log ("PUSHED" / "PUSH FAILED" / "COMMIT FAILED").
# Start (host): nohup setsid bash scripts/host_v6_commit.sh > /dev/null 2>&1 &
set -u
cd "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
LOG=results_v6/v6_commit.log
mkdir -p results_v6
until [[ -f results_v6/.v6_ready ]] && grep -q "=== final commit" results_v4/final_commit.log 2>/dev/null; do sleep 300; done
{
  echo "=== v6 commit $(date)"
  paths=()
  for p in dycon6 dycon5 dycon4 dycon docs scripts .gitignore; do [[ -e $p ]] && paths+=("$p"); done
  big=$(git ls-files -o -m --exclude-standard -- "${paths[@]}" | while read -r f; do
          [[ -f "$f" && $(stat -c %s "$f") -ge 99000000 ]] && echo "$f"; done)
  if [[ -n "$big" ]]; then echo "COMMIT FAILED: files >= 99 MB: $big"; exit 1; fi
  git add -- "${paths[@]}" || { echo "COMMIT FAILED: git add"; exit 1; }
  if git diff --cached --quiet; then echo "nothing to commit $(date)"; exit 0; fi
  git commit -q -m "DyCon v6: belief-row consensus (softmax certainty, max fusion, dynamic rounds); 12-seed chain results

Package dycon6/ (claim rows, public decoder, L_job / L_pred / L_int, v6 strategy matrix in the dashboard);
docs/DYCON6_FEASIBILITY.md sections 7-8 (implementation, gate and results filled by dycon6/scripts/chain_v6.sh).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || { echo "COMMIT FAILED: git commit"; exit 1; }
  git log --oneline -1
  for try in $(seq 1 24); do              # no credentials in a plain shell: retry hourly for a day (push from VS Code meanwhile)
    if GIT_TERMINAL_PROMPT=0 git push origin HEAD; then echo "PUSHED $(date)"; break; fi
    echo "PUSH FAILED $(date) (try $try of 24; push from VS Code, or set up a credential)"
    [[ $(git rev-list --count @{u}..HEAD 2>/dev/null) == 0 ]] && { echo "PUSHED (by someone else) $(date)"; break; }
    sleep 3600
  done
} >> "$LOG" 2>&1
