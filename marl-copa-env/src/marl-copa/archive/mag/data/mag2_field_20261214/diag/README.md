# Magnet2 early diagnosis (2026-12-14 evening, seeds 1001 and 1003, best_val checkpoints)

Training: Val M1 rose from -8.5 to 6.8 by 4.4 M steps, then flat (v4 ~ 100, Mag1 ~ 120). Same for both seeds.

`gate_stats.py <seed>` (3 S5 episodes, greedy), results in `gate_<seed>.json`:

| | seed 1001 | seed 1003 |
|---|---|---|
| share of action 0 (no force) | 0.999 | 1.000 |
| gate 2·sigmoid(f_A), home when carrying | 0.0019 | 0.0027 |
| gate, invader | 0.000 | 0.000 |
| sector value A_sec (rule value R_sec ≈ 4.3) | 0.000 | 0.000 |
| W (continuation) | 0.0003 | 0.0006 |
| known resources on the own map | 0 | 0 |

The learned field is flat (V = 0.5326 everywhere, ±1e-7; `field_seed1001.png`).

Mechanism (collapse to a fixed point):
1. Early, the behaviour policy (ε-greedy, nearly random) earns almost no individual reward, so the
   on-policy field TD (V(p_t) <- r_i + γ V(p_t+1)) says every option is worth less than its rule value.
2. The cheapest way to lower V is to drive every gate to 0 and W to 0, so it does (sigmoid saturates: no gradient back).
3. Flat field -> identical field features for all 5 actions -> identical Q (the head is action-equivariant
   by design) -> argmax ties -> action 0 -> agents stand still -> they never see resources -> no reward.
   The fixed point is self-consistent and cannot be left. The 6.8 score is invaders walking into agents parked at home.
