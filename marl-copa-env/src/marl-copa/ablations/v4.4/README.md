# ablations/v4.4/: DyCon v4.4 (observation-only messages)

What the method does, its inputs, where the learning is and what it achieves: [`dycon44/README.md`](../../dycon44/README.md).

| Folder | Arm | Consensus on the claims |
|---|---|---|
| `rule/data/tr_A_v44_rule` | `dycon44/config/v44_rule.yaml` | v4.3's fixed rule (freshness first) |
| `learned/data/tr_A_v44_learned` | `dycon44/config/v44_learned.yaml` | v4.2's learned response |

6 seeds each (1001-1011), written by `scripts/chain_ablations_20261217.sh` right after v4.3 (user 2026-12-23); paired
tests vs `tr_A_v42` and `tr_A_v43` in the same `data/` folders.

**Result (2026-12-24):** 128.4 (`rule`) and 127.7 (`learned`) against v4.2's 150.7, significantly worse. Map quality of v4 to v4.4:
`_tables/data/map_quality.txt`. Reading: report Part 4.10.
