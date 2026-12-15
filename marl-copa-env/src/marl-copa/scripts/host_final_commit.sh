#!/usr/bin/env bash
# HOST side of the campaign end (user 2026-12-11: "Commit 2, at the end, by chain_final.sh automatic"). Waits for
# results_v4/.final_ready (written by scripts/chain_final.sh in the container), then commits code, docs and results_v4
# on the current branch and pushes. Log: results_v4/final_commit.log ("PUSHED" / "PUSH FAILED" / "COMMIT FAILED").
# Start (host): nohup setsid bash scripts/host_final_commit.sh > /dev/null 2>&1 &
set -u
cd "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
LOG=results_v4/final_commit.log
until [[ -f results_v4/.final_ready ]]; do sleep 300; done
{
  echo "=== final commit $(date)"
  paths=()   # 2026-12-12: + dycon5 (chain_v5gen.sh) and dycon42 (DyCon v4.2 code), only the paths that exist
  for p in results_v4 docs dycon dycon4 dycon5 dycon42 dycon_mag1 dycon_umbra1 scripts .gitignore; do [[ -e $p ]] && paths+=("$p"); done
  big=$(git ls-files -o -m --exclude-standard -- "${paths[@]}" | while read -r f; do
          [[ -f "$f" && $(stat -c %s "$f") -ge 99000000 ]] && echo "$f"; done)
  if [[ -n "$big" ]]; then echo "COMMIT FAILED: files >= 99 MB: $big"; exit 1; fi
  git add -- "${paths[@]}" || { echo "COMMIT FAILED: git add"; exit 1; }
  git commit -q -m "Campaign 2026-12-11 results: auxQ, DyCon_Mag1, DyCon_Umbra1; final comparison report

Report section 22 filled by scripts/chain_final.sh; results_v4 tables and the auxQ arm.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || { echo "COMMIT FAILED: git commit"; exit 1; }
  git log --oneline -1
  for try in $(seq 1 24); do              # no credentials in a plain shell: retry hourly for a day (push from VS Code meanwhile)
    if GIT_TERMINAL_PROMPT=0 git push origin HEAD; then echo "PUSHED $(date)"; break; fi
    echo "PUSH FAILED $(date) (try $try of 24; push from VS Code, or set up a credential)"
    [[ $(git rev-list --count @{u}..HEAD 2>/dev/null) == 0 ]] && { echo "PUSHED (by someone else) $(date)"; break; }
    sleep 3600
  done
} >> "$LOG" 2>&1
