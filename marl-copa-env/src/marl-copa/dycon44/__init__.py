"""DyCon v4.4 (user 2026-12-19, code 2026-12-23): agents share OBSERVATIONS, not maps.

A layer over :mod:`dycon43` (rule arm) and :mod:`dycon42` (learned arm). Every step has one observation round, in which
an agent sends only what it sees now and the receivers write it into their own maps (no map is sent, relayed or merged),
followed by the 3 claim rounds of the base version. The map is encoded together with the observation. Plan and the
user's decisions D1-D19: ``docs/DYCON44_PLAN.md``.
Entry modules: ``dycon44.train``, ``run_seeds``, ``final_eval``, ``evaluate``, ``periodic_eval``.
Configs: ``dycon44/config/v44_rule.yaml``, ``v44_learned.yaml``.
"""
