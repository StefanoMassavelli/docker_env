# Changelog, dycon45

## 1.1.0 (2027-01-02)
- Encoder `goal` and its configs (`v45_goal*.yaml`): the action network reads only the robot itself, the teammates in sight and its
  task (user 2027-01-02). The other encoders are unchanged: trained runs replay identically.

## 1.0.0 (2027-01-01)
- First version: shared learned values, exact solver, twin without exchange, hand-written values, two encoders, intent labels
  from the environment, `sync_delay`.
- For it, `dycon42/install.py` `IntentRecorder.label` became a method of its own; its labels are unchanged.
