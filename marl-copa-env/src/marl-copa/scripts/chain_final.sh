#!/usr/bin/env bash
# End of the 2026-12-11 campaign (user): waits for chain_auxq / chain_mag1 / chain_umbra1, then
#   1. python3 -B -m dycon4.final_report  -> r_evals/final_compare_<date>/ (box plots, tables, FINDINGS.txt, workflows);
#   2. fills docs/TECHNICAL_REPORT.md section 22 with the three arms' tables and the top of FINDINGS.txt;
#   3. touches results_v4/.final_ready, which the host helper scripts/host_final_commit.sh turns into commit 2 + push
#      (the container has no .git).
# Start (host): docker exec -d -w /root/marl-copa copa_lab_rtx50 bash scripts/chain_final.sh   Log: results_v4/chain_final.log
set -u
cd /root/marl-copa 2>/dev/null || cd "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
[[ -f /.dockerenv ]] || { echo "run inside the container"; exit 1; }
exec >> results_v4/chain_final.log 2>&1
echo "=== start final $(date)"
sleep 120
while pgrep -f "[c]hain_(auxq|mag1|umbra1|arm|v5gen).sh" > /dev/null; do sleep 300; done
for f in results_v4/chain_auxq.log results_mag1/chain_mag1.log results_umbra1/chain_umbra1.log; do
  grep -q "=== all done" "$f" 2>/dev/null || echo "CHAIN NOT COMPLETE: $f (the report is built with what exists)"
done
echo "=== final report $(date)"
OUT=$(OMP_NUM_THREADS=2 python3 -B -m dycon4.final_report --no-new 2>&1 | tail -1)
if [[ ! -d "$OUT" ]]; then echo "FINAL REPORT FAILED: $OUT"; exit 1; fi
echo "FINAL REPORT $OUT $(date)"
python3 - "$OUT" <<'PY'
import sys
from pathlib import Path
out = Path(sys.argv[1])
rep = Path('docs/TECHNICAL_REPORT.md')
s = rep.read_text()
head = '## 22. Campaign 2026-12-11: auxQ, Mag1, Umbra1 (results)'
i = s.index(head)
j = s.find('\n## Appendix A.', i)
parts = [head, '', '*Filled in automatically by `scripts/chain_final.sh` from the chain tables (S5, best_val; Welch). '
         'Folder: `%s`.*' % out.relative_to(Path.cwd()) if out.is_absolute() else out, '']
for name, f in (('auxQ (problem 1)', 'results_v4/auxq_compare_S5.txt'), ('DyCon_Mag1', 'results_mag1/mag1_compare_S5.txt'),
                ('DyCon_Umbra1', 'results_umbra1/umbra1_compare_S5.txt')):
    t = Path(f).read_text() if Path(f).exists() else '(no table: the chain did not finish)'
    parts += ['### %s' % name, '', '```', t.strip(), '```', '']
fnd = (out / 'FINDINGS.txt').read_text().splitlines()
parts += ['### Findings sorted by p-value (`FINDINGS.txt`, first 40 lines)', '', '```'] + fnd[:40] + ['```', '']
s = s[:i] + '\n'.join(str(p) for p in parts) + '\n' + s[j:]
rep.write_text(s)
print('report section 22 filled')
PY
touch results_v4/.final_ready
echo "=== all done final $(date)"
