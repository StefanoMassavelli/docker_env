# DyCon_Mag1: MAGNET on the DyCon v5 machinery

**Design:** `docs/MAGNET_IMPLEMENTATION.md`. **Full description:** `docs/TECHNICAL_REPORT.md` §19, `docs/ALGORITHMS.md` §11. **Workflow diagram:** `docs/figures/workflow_mag1.png`.

**In one sentence:** agents negotiate per-entity importances and claim rows over the radio; each builds a personal potential field from them, and acts on the field's descent, $Q_i(a) = -\beta\,\Delta\Phi_i(a) + \rho(\cdot)_a$.

| File | Content |
|---|---|
| `install.py` | patch layer over `dycon5`: the `mag1` config section, `results_mag1/`, the factory, child rewrite, delayed-window intent labels, the Mag1 losses |
| `field.py` | kernel, field, entity features, skip prior, look-ahead (pure torch) |
| `agent.py` | `Mag1Agent` (forward step), `mag1_losses`, `check_config` |
| `config/defaults.yaml`, `config/mag1.yaml` | keys (off by default) and the run configuration |
| `scripts/chain_mag1.sh` | `tr_A_mag1`, 6 seeds, S5, 1 outlier removed |
| `tests/test_mag1.py` | 11 tests (design §6) |

**Deviations from the design (main arm only):**
- **Intent label:** the slot within `r_reach` of the agent 12 steps after the window start (windows are pushed 8 steps late; the delay must be a multiple of 4).
- **Turned off:** `L_job` and job exploration. The consensus-timing switches are refused.
- **Psi:** `u` travels inside ψ (`d_psi` 54), so the message-bytes metric counts it.
- **Not built yet:** the M0 scripted gate and the ablation arms.

**Run:**
- train: `python3 -B -m dycon_mag1.train --tag T --seed 1001`;
- chain: `bash dycon_mag1/scripts/chain_mag1.sh` (inside the container);
- tests: `python3 -B -m unittest discover -s dycon_mag1/tests -t .`
