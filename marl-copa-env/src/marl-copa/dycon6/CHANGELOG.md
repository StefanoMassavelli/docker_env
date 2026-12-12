# dycon6 changelog

## 6.0.0 (2026-12-12)
**Requested by the user** (specification "DyCon v6: consensus on a per-agent belief row"; corrections of 2026-12-11 and
2026-12-12).
- First version: claim rows with softmax certainty, max fusion per agent, dynamic rounds (standard) and the
  `v6.fixed_rounds` flag, priority tie-break, public decoder, context attention, `L_job` / `L_pred` / `L_int`.
- v6 strategy recording and GIF (`viz.py`); the problem-3 measure and gate (`homogeneity.py`).
- Chain `scripts/chain_v6.sh`: 12 seeds after the 2026-12-11 campaign, killed after 3 seeds unless the mean same-target
  pairs are at most 0.25.
