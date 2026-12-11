# DyCon_Mag1 changelog

## 1.0.0 (2026-12-11)
**Requested by the user:** "implement Magnet code, as DyCon_Mag1".
- First implementation of the main MAGNET arm, following `docs/MAGNET_IMPLEMENTATION.md` §4–6:
  - importance copies and their consensus;
  - the personal field with the skip prior, learned amplitudes and claim repulsion;
  - the own claim row set from the field every round;
  - the field readout with a ballistic look-ahead and a residual;
  - `L_res` and `L_int` (delayed-window intent labels).
- Tests: 11, passing.
