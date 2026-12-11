# DyCon_Umbra1 changelog

## 1.0.0 (2026-12-11)
**Requested by the user:** "implement Umbra code, as DyCon_Umbra1".
- First implementation of UMBRA-lite V0, following `docs/UMBRA_IMPLEMENTATION.md` §3–11:
  - the option-level policy with 12 candidates, intercept point and navigator;
  - student prices with per-slot radio averaging, and the one-round claim protocol;
  - the hindsight LP oracle and the teacher, with L_dual and L_distill and α annealing;
  - the unchanged COPA mixer on price-adjusted utilities, with a TD target on the post-claim choice.
- Tests: 10, passing. The Theorem-2 numerical check fails on 7 of 60 instances with one claim round; this is recorded in `NOTES.md`, and the protocol was not changed.
