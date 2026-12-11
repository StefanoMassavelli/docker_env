# DyCon_Umbra1: UMBRA-lite (variant V0) on the DyCon map and radio

**Design:** `docs/UMBRA_IMPLEMENTATION.md`. **Full description:** `docs/TECHNICAL_REPORT.md` §20, `docs/ALGORITHMS.md` §12. **Workflow diagram:** `docs/figures/workflow_umbra1.png`.

**In one sentence:** agents agree on a **price** per contested entity (6 resources + invader) and best-respond at the option level, $\tilde u_i(e) = Q_i(e) - \lambda_i(e)$ over 12 candidate targets. A one-round claim protocol resolves duplicate choices, and a scripted navigator turns the target into a force.

| File | Content |
|---|---|
| `install.py` | patch layer over `dycon5`: config, `results_umbra1/`, factory, child rewrite, the policy (claim + navigator), replay windows (option as action, LP duals), the Umbra1 loss |
| `candidates.py` | 12 candidates, intercept point, scout anchors, features, navigator |
| `agent.py` | `Umbra1Agent` (encoder, map, student prices, per-slot price averaging, GRU, entity-pointer Q) |
| `claim.py` | one-round claim protocol |
| `oracle.py` | hindsight assignment LP and its duals (scipy HiGHS) |
| `teacher.py` | Price-Teacher (global state, training only) |
| `config/defaults.yaml`, `config/umbra1.yaml` | keys (off by default) and the run configuration |
| `scripts/chain_umbra1.sh` | `tr_A_umbra1`, 6 seeds, S5, 1 outlier removed |
| `tests/test_umbra1.py` | 10 tests (design §11) |
| `NOTES.md` | the Theorem-2 numerical check (written by the test) |

**Deviations from the design (V0 only):**
- **Price averaging:** equal weights over i and the heard holders, instead of Metropolis–Hastings (the senders' degrees are not in the message).
- **Claim round:** reuses the last consensus round's links instead of an extra (K+1)-th round.
- **Reconnection rule:** off (it steers primitive actions).
- **LP time cost:** β_t is a running mean of the reward per step per agent.
- **Not built yet:** the U0 gate and V1–V5.

**Run:**
- train: `python3 -B -m dycon_umbra1.train --tag T --seed 1001`;
- chain: `bash dycon_umbra1/scripts/chain_umbra1.sh`;
- tests: `python3 -B -m unittest discover -s dycon_umbra1/tests -t .`
