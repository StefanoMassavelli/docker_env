# Changelog, dycon44

## 2027-01-01
- Mode B with `--ego` (2027-01-01): landmark tracks enter through the map only; no "seen empty" reports from a cone.

## 1.0.0 (2026-12-23)
- First version (user: "write code for v4.4"): observation round, `observe_reported`, map entries as encoder tokens, arms
  `rule` (v4.3's rule) and `learned` (v4.2's response), `map_quality.py`.
- For it, `dycon42/v5_agent.py` gained three overridable methods (`encode`, `own_map`, `own_psi`) used by the v4.2 and
  v4.3 steps; their outputs are byte-identical to before.
