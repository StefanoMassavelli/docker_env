#!/usr/bin/env bash
# HOST side of the campaign 2026-12-17 end (user 2026-12-16: "at the end of all the training + validation scenarios
# commit and push on git"). Waits for results_v42/.campaign_20261217_done (written by scripts/chain_20261217.sh in the
# container), then commits code, docs (with docs/campaign_20261217_summary.txt) and configs on the current branch and
# pushes. results_v42/ and results_mag3/ are git-ignored (only the summary in docs/ is committed).
# Log: results_v42/commit_20261217.log ("PUSHED" / "PUSH FAILED" / "COMMIT FAILED").
# Start (host): nohup setsid bash scripts/host_commit_20261217.sh > /dev/null 2>&1 &
set -u
cd "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
LOG=results_v42/commit_20261217.log
until [[ -f results_v42/.campaign_20261217_done ]]; do sleep 300; done
{
  echo "=== campaign commit $(date)"
  paths=()
  for p in docs dycon4 dycon42 dycon_mag3 scripts .gitignore; do [[ -e $p ]] && paths+=("$p"); done
  big=$(git ls-files -o -m --exclude-standard -- "${paths[@]}" | while read -r f; do
          [[ -f "$f" && $(stat -c %s "$f") -ge 99000000 ]] && echo "$f"; done)
  if [[ -n "$big" ]]; then echo "COMMIT FAILED: files >= 99 MB: $big"; exit 1; fi
  git add -- "${paths[@]}" || { echo "COMMIT FAILED: git add"; exit 1; }
  git commit -q -m "Campaign 2026-12-17 results: Magnet3, v4.2 consensus batch and coefficient arms

Summary in docs/campaign_20261217_summary.txt (written by scripts/chain_20261217.sh).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || { echo "COMMIT FAILED: git commit"; exit 1; }
  git log --oneline -1
  for try in $(seq 1 24); do              # no credentials in a plain shell: retry hourly for a day (push from VS Code meanwhile)
    if GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND='ssh -i ~/.ssh/id_ed25519_docker_env -o IdentitiesOnly=yes' git push git@github.com:StefanoMassavelli/docker_env.git results-v4; then echo "PUSHED $(date)"; break; fi
    echo "PUSH FAILED $(date) (try $try of 24; push from VS Code, or set up a credential)"
    [[ $(git rev-list --count @{u}..HEAD 2>/dev/null) == 0 ]] && { echo "PUSHED (by someone else) $(date)"; break; }
    sleep 3600
  done
} >> "$LOG" 2>&1
