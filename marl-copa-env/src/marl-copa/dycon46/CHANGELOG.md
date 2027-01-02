# Changelog, dycon46

## 1.1.0 (2027-01-02)
- Encoder `goal` and its configs (`v46_goal*.yaml`): the action network reads only the robot itself, the teammates in sight and its
  task (user 2027-01-02). The other encoders are unchanged: trained runs replay identically.

## 1.0.1 (2027-01-02)
- `v46.lambda_neg` 0.1 -> 1.0 before the first training (200k-step probes).

## 1.0.0 (2027-01-01)
- First version: attention over the messages of two rounds, claim check on the scores of the third, `L_neg`, twin.
- Uses v4.5's agent through its hooks (`start_rounds`, `after_round`, `soft_choice`, `solve`, `step_loss`).
