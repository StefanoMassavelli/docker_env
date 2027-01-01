# DyCon vs COPA vs A-QMIX: technical report

*Status 2026-12-18: rearranged by question and by method (Parts 1-7) and extended; the previous report is kept word for word as Appendix A. **Update 2026-12-27:** campaign 2026-12-17 (Part 6.13) and the ablation chain (Part 6.15) are finished; v4.3 and v4.4 are trained. Paths are relative to `src/marl-copa/`; result paths are given in the new layout, old path in parentheses (see "How to read this report").*

## Contents

- [How to read this report](#how-to-read-this-report)
- [Part 1. Why consensus, why learned, why not just communication](#part-1-why-consensus-why-learned-why-not-just-communication)
  - [1.1 The problem: decentralised task allocation under partial observation and a bad radio](#11-the-problem-decentralised-task-allocation-under-partial-observation-and-a-bad-radio)
  - [1.2 What "just communication" means here: the baselines](#12-what-just-communication-means-here-the-baselines)
  - [1.3 What consensus adds](#13-what-consensus-adds)
  - [1.4 Why the agreement is learned, and which part of it](#14-why-the-agreement-is-learned-and-which-part-of-it)
  - [1.5 The evidence, for and against](#15-the-evidence-for-and-against)
  - [1.6 What this implies](#16-what-this-implies)
  - [1.7 v4.3: what a fixed rule can say about a learned consensus](#17-v43-what-a-fixed-rule-can-say-about-a-learned-consensus)
- [Part 2. Design-choice taxonomy](#part-2-design-choice-taxonomy)
  - [2.1 How to read this part](#21-how-to-read-this-part)
  - [2.2 Environment and task](#22-environment-and-task)
  - [2.3 Observations and sensing](#23-observations-and-sensing)
  - [2.4 Communication channel and messages](#24-communication-channel-and-messages)
  - [2.5 Consensus](#25-consensus)
  - [2.6 Map memory and the job layer](#26-map-memory-and-the-job-layer)
  - [2.7 Networks](#27-networks)
  - [2.8 Losses](#28-losses)
  - [2.9 Training protocol, compute and evaluation](#29-training-protocol-compute-and-evaluation)
  - [2.10 v4.3's requisites in detail: when does the theorem apply?](#210-v43s-requisites-in-detail-when-does-the-theorem-apply)
  - [2.11 Historical elements (v2 and earlier), for reference](#211-historical-elements-v2-and-earlier-for-reference)
  - [2.12 Reading the taxonomy](#212-reading-the-taxonomy)
- [Part 3. Environment, observations and communication](#part-3-environment-observations-and-communication)
  - [3.1 The task in one paragraph](#31-the-task-in-one-paragraph)
  - [3.2 Geometry and entities](#32-geometry-and-entities)
  - [3.3 Dynamics: who can catch the invader](#33-dynamics-who-can-catch-the-invader)
  - [3.4 Reward](#34-reward)
  - [3.5 One environment step, in order](#35-one-environment-step-in-order)
  - [3.6 Characteristics, teams and scenario sets](#36-characteristics-teams-and-scenario-sets)
  - [3.7 Observations: what the environment returns and what an agent may use](#37-observations-what-the-environment-returns-and-what-an-agent-may-use)
  - [3.8 Mode A: the visibility disc (all methods)](#38-mode-a-the-visibility-disc-all-methods)
  - [3.9 The shared map (DyCon v4, v4.2, v4.3)](#39-the-shared-map-dycon-v4-v42-v43)
  - [3.10 Mode B: the onboard cone (DyCon only)](#310-mode-b-the-onboard-cone-dycon-only)
  - [3.11 What each method sees and hears when it acts](#311-what-each-method-sees-and-hears-when-it-acts)
  - [3.12 The radio channel (DyCon and the radio baselines)](#312-the-radio-channel-dycon-and-the-radio-baselines)
  - [3.13 Episodes](#313-episodes)
  - [3.14 Evaluation protocol](#314-evaluation-protocol)
- [Part 4. Methods](#part-4-methods)
  - [4.1 What every method shares](#41-what-every-method-shares)
  - [4.2 A-QMIX and its variants (baselines)](#42-a-qmix-and-its-variants-baselines)
  - [4.3 COPA (coach-player baseline)](#43-copa-coach-player-baseline)
  - [4.4 DyCon v4: explicit jobs, explicit map, averaged plan](#44-dycon-v4-explicit-jobs-explicit-map-averaged-plan)
  - [4.5 DyCon v4.2: claim tables, max fusion, teammates' intentions in the critic](#45-dycon-v42-claim-tables-max-fusion-teammates-intentions-in-the-critic)
  - [4.6 DyCon v4.3: v4.2 with a fixed, proven consensus rule](#46-dycon-v43-v42-with-a-fixed-proven-consensus-rule)
  - [4.7 DyCon v5: task-agnostic jobs (archived)](#47-dycon-v5-task-agnostic-jobs-archived)
  - [4.8 Failed and deleted designs: Mag1, Mag2, Mag3, Umbra1](#48-failed-and-deleted-designs-mag1-mag2-mag3-umbra1)
  - [4.9 Side by side](#49-side-by-side)
  - [4.10 DyCon v4.4: agents share observations, not maps (added 2026-12-23)](#410-dycon-v44-agents-share-observations-not-maps-added-2026-12-23)
- [Part 5. Results](#part-5-results)
  - [5.1 How to read the numbers](#51-how-to-read-the-numbers)
  - [5.2 The main comparison: 12 seeds, radius 0.1 L, mode A](#52-the-main-comparison-12-seeds-radius-01-l-mode-a)
  - [5.3 v4.2 against v4, seed by seed](#53-v42-against-v4-seed-by-seed)
  - [5.4 Radius 0.2 L: when every agent sees more](#54-radius-02-l-when-every-agent-sees-more)
  - [5.5 Mode B: the onboard cone](#55-mode-b-the-onboard-cone)
  - [5.6 Generalisation: team size and several invaders](#56-generalisation-team-size-and-several-invaders)
  - [5.7 Robustness at test time](#57-robustness-at-test-time)
  - [5.8 Homogeneity: do the agents split the work?](#58-homogeneity-do-the-agents-split-the-work)
  - [5.9 Archived and failed methods (record)](#59-archived-and-failed-methods-record)
  - [5.10 What is established and what is not](#510-what-is-established-and-what-is-not)
  - [5.11 Caveats](#511-caveats)
- [Part 6. Ablations](#part-6-ablations)
  - [6.1 How to read this part](#61-how-to-read-this-part)
  - [6.2 v4: does the consensus matter?](#62-v4-does-the-consensus-matter)
  - [6.3 v4: which memory does it need?](#63-v4-which-memory-does-it-need)
  - [6.4 v4: is the plan needed as an input to the action?](#64-v4-is-the-plan-needed-as-an-input-to-the-action)
  - [6.5 v4: observation radius](#65-v4-observation-radius)
  - [6.6 v4: frozen schedules](#66-v4-frozen-schedules)
  - [6.7 v4 mode B: sensor shape and range](#67-v4-mode-b-sensor-shape-and-range)
  - [6.8 A-QMIX: memory and communication arms (the "fair baselines")](#68-a-qmix-memory-and-communication-arms-the-fair-baselines)
  - [6.9 Pre-v4 ablations (v1.5 / v2, archived)](#69-pre-v4-ablations-v15--v2-archived)
  - [6.10 v4.2: the consensus questions](#610-v42-the-consensus-questions)
  - [6.11 v4.2: observation radius 0.2 L](#611-v42-observation-radius-02-l)
  - [6.12 v4.2: explicit or latent jobs (archived arm)](#612-v42-explicit-or-latent-jobs-archived-arm)
  - [6.13 v4.2: the coefficient arms (`job`, `pred`, `int` × 0 / 0.2 / 0.3)](#613-v42-the-coefficient-arms-job-pred-int--0--02--03)
  - [6.14 Status of the v4 ablations repeated on v4.2 (Research log §23.7)](#614-status-of-the-v4-ablations-repeated-on-v42-research-log-237)
  - [6.15 The ablation chain: the learned layers of v4.2, v4.3 and v4.4 (finished 2026-12-27)](#615-the-ablation-chain-the-learned-layers-of-v42-v43-and-v44-finished-2026-12-27)
  - [6.16 What the ablations say together](#616-what-the-ablations-say-together)
- [Part 7. Open problems and next steps](#part-7-open-problems-and-next-steps)
  - [7.1 The short version](#71-the-short-version)
  - [7.2 Register: every problem from the Research log, with its status](#72-register-every-problem-from-the-research-log-with-its-status)
  - [7.3 Open scientific questions](#73-open-scientific-questions)
  - [7.4 Open points of v4.3](#74-open-points-of-v43)
  - [7.5 Open points of the environment and of the evaluation coverage](#75-open-points-of-the-environment-and-of-the-evaluation-coverage)
  - [7.6 Closed, frozen and failed lines (for the record)](#76-closed-frozen-and-failed-lines-for-the-record)
  - [7.7 Next steps](#77-next-steps)
  - [7.8 Decisions that need the user](#78-decisions-that-need-the-user)
- [Appendix A. Research log (the report up to 2026-12-17, kept word for word)](#appendix-a-research-log-the-report-up-to-2026-12-17-kept-word-for-word)
  - [Research log §0. Summary](#0-summary)
  - [Research log §1. Notation](#1-notation)
  - [Research log §2. Environment](#2-environment)
  - [Research log §3. Observations](#3-observations)
  - [Research log §4. Shared building blocks](#4-shared-building-blocks)
  - [Research log §5. A-QMIX and A-QMIX-full (baselines)](#5-a-qmix-and-a-qmix-full-baselines)
  - [Research log §6. COPA (coach-player baseline)](#6-copa-coach-player-baseline)
  - [Research log §7. DyCon (decentralised consensus)](#7-dycon-decentralised-consensus)
  - [Research log §8. Old vs new DyCon training](#8-old-vs-new-dycon-training)
  - [Research log §9. Mode A vs mode B](#9-mode-a-vs-mode-b)
  - [Research log §10. The role of the consensus (focus)](#10-the-role-of-the-consensus-focus)
  - [Research log §11. Evaluation protocol](#11-evaluation-protocol)
  - [Research log §12. Current results](#12-current-results)
  - [Research log §13. Training cost](#13-training-cost)
  - [Research log §14. Investigation leads](#14-investigation-leads)
  - [Research log §15. Twelve-seed results and the validity of the claims (2026-12-07)](#15-twelve-seed-results-and-the-validity-of-the-claims-2026-12-07)
  - [Research log §16. DyCon v5: no task-specific job rules (implemented 2026-12-07, trained 2026-12-10)](#16-dycon-v5-no-task-specific-job-rules-implemented-2026-12-07-trained-2026-12-10)
  - [Research log §17. Is the plan needed as an input? tr_A_v4_noplanQ (2026-12-10)](#17-is-the-plan-needed-as-an-input-tr_a_v4_noplanq-2026-12-10)
  - [Research log §18. Problem 1 arm: auxiliary plan-aware critic tr_A_v4_auxQ (2026-12-11, training)](#18-problem-1-arm-auxiliary-plan-aware-critic-tr_a_v4_auxq-2026-12-11-training)
  - [Research log §19. DyCon_Mag1: MAGNET implemented (dycon_mag1/, 2026-12-11)](#19-dycon_mag1-magnet-implemented-dycon_mag1-2026-12-11)
  - [Research log §20. DyCon_Umbra1: UMBRA-lite V0 implemented (2026-12-11) — FAILED BADLY, code and results deleted](#20-dycon_umbra1-umbra-lite-v0-implemented-2026-12-11--failed-badly-code-and-results-deleted)
  - [Research log §21. Open problems (2026-12-11, updated 2026-12-15)](#21-open-problems-2026-12-11-updated-2026-12-15)
  - [Research log §22. Campaign 2026-12-11: auxQ, Mag1, Umbra1 (results)](#22-campaign-2026-12-11-auxq-mag1-umbra1-results)
  - [Research log §23. DyCon v4.2: v4's jobs with belief-row consensus (2026-12-14/15)](#23-dycon-v42-v4s-jobs-with-belief-row-consensus-2026-12-1415)
  - [Research log, Appendix A. Default hyperparameters](#appendix-a-default-hyperparameters)
  - [Research log, Appendix B. File map](#appendix-b-file-map)
- [Appendix A2. Sentences replaced in Parts 1 to 7](#appendix-a2-sentences-replaced-in-parts-1-to-7)
- [Appendix B. File map (layout of 2026-12-18)](#appendix-b-file-map-layout-of-2026-12-18)
  - [B.1 The tree at a glance](#b1-the-tree-at-a-glance)
  - [B.2 Why the code is layered, and how a version is plugged in](#b2-why-the-code-is-layered-and-how-a-version-is-plugged-in)
  - [B.3 Code packages, one by one](#b3-code-packages-one-by-one)
  - [B.4 Topic → file (the Research log's file map, brought up to date)](#b4-topic--file-the-research-logs-file-map-brought-up-to-date)
  - [B.5 The results layout](#b5-the-results-layout)
  - [B.6 Dated result folders (from the dry run)](#b6-dated-result-folders-from-the-dry-run)
  - [B.7 Ablation folders](#b7-ablation-folders)
  - [B.8 `archive/` after the move](#b8-archive-after-the-move)
  - [B.9 How to find a run or an old path](#b9-how-to-find-a-run-or-an-old-path)
  - [B.10 Default hyperparameters of v4, v4.2 and v4.3](#b10-default-hyperparameters-of-v4-v42-and-v43)

---

## How to read this report

**What changed and why.** Until 2026-12-17 this report grew by date. Each campaign added a new section at the
end (§15 on 2026-12-07, §16 on v5, ... §23 on v4.2), and corrections were made where the old text stood. After
23 sections, finding out what one method does and how well it works meant reading many sections from different
dates, some of which later sections had overtaken. The report is therefore **rearranged**. The current knowledge is
now ordered by question and by method. The old text is kept word for word as a research log, so the history and every
earlier statement can still be checked. Nothing was shortened: the user's rule is that no existing sentence is deleted.

**The structure.**

| Part | Title | What it gives | Read it for |
|---|---|---|---|
| Preface | How to read this report | this section | conventions |
| 1 | Why consensus, why learned, why not just communication | the problem, what consensus is supposed to add over plain messages, the evidence for and against | the argument of the project |
| 2 | Design-choice taxonomy | every design element of every method, classed (requisite, tunable, user choice, restriction, ...) with its evidence | which parts were tested and which never were |
| 3 | Environment, observations and communication | the task, the reward, the two observation modes, the shared map, the radio, the evaluation sets | what the agents can know |
| 4 | Methods | A-QMIX, COPA, DyCon v4, v4.2, v4.3, and the archived or failed designs (v5, Mag1-3, Umbra1), each with its learned parts and its cost | how each method works, with code locations |
| 5 | Results | the headline comparisons as tier lists, with tests, and a table of what is established and what is not | how well each method works |
| 6 | Ablations | every arm that switches one piece off, by method, with its question and its answer | which piece earns its place |
| 7 | Open problems and next steps | every open question with its status and evidence, and the plan | what is not known yet, and what runs next |
| Appendix A | Research log | the previous `docs/TECHNICAL_REPORT.md`, every line verbatim (sections 0-23 and its own appendices) | the history, and the original wording of every claim |
| Appendix A2 | Replaced sentences | text corrected in Parts 1-7, word for word, with date and reason | what the report said before |
| Appendix B | File map | where each topic lives in the code and in the results | finding files |

Parts 1-7 describe the **current** state. Appendix A describes the state **at the date of each section**. Where the two
differ, Parts 1-7 are right. Each part names the Research log sections it rewrites, and the old statement can be
read there in full.

**Cross-references.**
- "Part 4.5", or "§4.5" inside Part 4, means a section of Parts 1-7.
- "Research log §N" means section N of Appendix A, with the old numbering (for example Research log §23.7 is the
  old "§23.7 To do: the v4 ablations and tests, repeated on v4.2").
- The Research log has its own "Appendix A. Default hyperparameters" and "Appendix B. File map". Inside the log they
  keep these names. Elsewhere they are called "Research log, Appendix A" and "Research log, Appendix B", so they are
  not confused with this report's appendices.

**Paths.**
- Code paths are relative to `src/marl-copa/`. Line numbers are those of branch `reorg-v43`; they can move by a few
  lines in later commits, so the function name is given as well where one exists.
- Result files are cited by their place in the **new results layout**, with the old place in parentheses, for
  example `ablations/v4/auxQ/data/auxq_compare_S5.txt` (was `results_v4/auxq_compare_S5.txt`). The new layout is
  `results/<YYYY-MM-DD>_<label>/{media,data}` for main runs and analyses,
  `ablations/<method>/<ablation>/{media,data}` for ablations, and `archive/{v5,mag,pre-v4}/{media,data}` for
  archived lines (`scripts/oneoff/reorganize_20261217.py:1-10`).
- **The Research log keeps its old paths** (`results_v4/`, `results_v42/`, `r_evals/`, ...), because it is verbatim.
  To find where an old path went:
  - read `archive/MOVES.tsv`, one line `old<TAB>new|DELETED<TAB>bytes` per moved or deleted item, written by the
    reorganisation when it is applied (`reorganize_20261217.py:9`, `:380`); or
  - call `dycon.paths.moved("<old path>")` (`dycon/paths.py:75-98`). It returns the new folder or folders. An
    `r_evals` folder can map to two places, because its figures went to `media/` and the rest to `data/`.
- **Until the reorganisation is applied** (it is planned after campaign 2026-12-17, Part 7.7.2), the files are still
  at their old places, and the mapping is the dry run `scripts/oneoff/reorganize_20261217_dryrun.txt`. Files written
  after the dry run get their new place from the script's rules (`reorganize_20261217.py:58-79`, table `LOOSE`).
  Parts that cite such a file say "by rule". Files with neither a dry-run entry nor a rule (for example the weekly
  report `r_evals/campaign_20261217/week_2026-12-18.md`) are cited by their old path only, and this is said.

**Numbers and tests.** These hold everywhere unless a table says otherwise (details in Part 5.1):
- The reward is the S5 episode reward: 5 agents, unseen characteristics, 1 invader, 1000 stored episodes per seed,
  greedy policy, the `best_val` checkpoint. Mode A (visibility disc) at radius 0.1 L.
- Mean ± std over the **seed means**. All seeds kept is the main result. The trimmed tables (the seeds farthest from
  the median removed by a rule fixed before training, `dycon4/outliers.py`) are a sensitivity check.
- Welch's t-test when the seed sets differ, paired t-test on the same seeds. "Not significant" means "not detectable
  with these seeds", not "equal". No correction for multiple comparisons, unless a table says so.
- Comparison tables are **tier lists**: best reward first, with a rank column.
- Every number comes from a file named next to it. A statement without a file is marked as a reading, a hypothesis
  or an assumption.

**Names.** `+<name>` is a 12-seed run (for example `+v4A_std`, `+v42A`). `tr_A_<name>` is a mode-A run and
`tr_Bego_<name>` a mode-B run with the ego frame, usually with 3 or 6 seeds. DyCon versions:
- **v4**: explicit jobs, shared map, averaged plan.
- **v4.2**: claim tables, max fusion, a learned response and the teammates' intentions in the critic. It was called
  "v6x" before 2026-12-15; "v4.2 latent" is the former "v6".
- **v4.3**: v4.2 without the learned response, with a fixed max rule and a proof. Trained: 139.6, 11 points below v4.2
  on the same 6 seeds, not significant (Part 6.15).
- **v4.4**: observations instead of maps in the messages (Part 4.10). Trained: about 128, clearly worse than v4.2.
- **v5** (task-agnostic) is archived. Mag1, Mag2, Mag3 and Umbra1 failed or were stopped; they are kept as records.

**Status date.** The parts were written on 2026-12-18. Campaign 2026-12-17 was still running then (Part 7.7.1). Each
part gives the time of its last reading of the live logs. **The campaign ended on 2026-12-23 at 04:09 JST.** Its final results
are in Part 6.10 (`K5`, `noMap`) and Part 6.13 (loss weights); where a passage below still says "training" or "queued" for one
of these arms, those two parts hold the result.

**Suggested reading paths.**
- *The result in five minutes:* Part 5.10 (what is established), Part 6.16 (the ablations together), Part 7.2 (open
  problems).
- *The method:* Part 1, then Part 4.4-4.6, then Part 2 for the design choices that were never tested.
- *To check a claim:* the part's table → its source file → the matching Research log section for the original
  wording.

---

## Part 1. Why consensus, why learned, why not just communication

This part explains the question the project asks, what each family of methods does about it, and what the result
files say so far. It is meant to be read before the methods (Part 4) and the results (Part 5). Every number below comes
from a result file, cited by its path in the new layout and, in parentheses, by its old path. Code is cited as
`file:line` relative to `src/marl-copa/`. Older sections of this report are cited as "Research log §N" (Appendix A).

Short answer, for the impatient reader:
- **The problem is a coordination problem under bad information.** Each robot sees a disc of 0.65 m in a 6.5 m arena
  and talks over a radio that loses and delays messages. Most of the reward depends on *who does what*.
- **"Just communication"** (A-QMIX with memory, map and the same radio) closes part of the gap to the omniscient
  coach. DyCon v4 (communication plus an agreed job plan) is better than it on the same seeds (§1.5.1).
- **The agreement itself is worth little in reward.** Switching the consensus off costs v4 −4.1 points on 12 seeds
  (p = 0.45), v4.2 gains +1.9 without its claim exchange (p = 0.70), and a trained v4 keeps about 96 % of its reward
  (138.0 of 143.2, `results/2026-12-10_plan_knockout/data/knockout_summary.txt`, was
  `r_evals/plan_knockout_20261210/knockout_summary.txt`, row `v4_std both`)
  when the plan channel is knocked out at test time (§1.5.2 to §1.5.4).
- **The shared map looks like what carries v4.2's information** (added 2026-12-18, 20:12 JST). v4.2 trained without
  map sharing (`noMap`, claims still exchanged) loses −12.6 on the same 6 seeds, lower on 5 of 6 (paired p = 0.077,
  Welch p = 0.033; `ablations/v4.2/noMap/data/v42_noMap_paired.txt`, by rule; was `results_v42/v42_noMap_paired.txt`). Suggestive, not established (Part 6.10).
- **What the plan does matter for is learning.** Without a plan as an input, v4 collapses to the level of the
  A-QMIX memory baselines (§1.5.3).
- **v4.3** (a fixed rule with a proof of agreement) was built to ask whether the agreement must be learned at all (§1.7). It
  changes three things at once (response, fusion key, `L_job` target), so it is not a clean test. Result (2026-12-27): 139.6
  against 150.7, −11.1 (p = 0.086); no answer at 6 seeds (Part 6.15).
- **Own skills are not used.** v4 and v4.2 pick colours no better than chance (skill per pick-up 0.504 and 0.497 on 12 seeds;
  chance 0.497, always the best colour 0.698), while A-QMIX reaches 0.563, A-QMIX with memory and radio 0.590 and COPA 0.645.
  So the robots agree on jobs that ignore who is good at what (Part 7.3.8). v4.5 is built to correct this.

### 1.1 The problem: decentralised task allocation under partial observation and a bad radio

**The task** (details in Part 3, Research log §2). A team of 3 to 5 robots shares a 6.5 m × 6.5 m arena. They pick up
coloured resources, carry them home, and intercept an invader that walks straight to home. The reward is COPA's,
unchanged (`copa/environment/mpe84.py`, Research log §2.4):
- a pick-up is worth $10\,c_{i,k}$, where $c_{i,k}\in[0.1, 0.9]$ is robot $i$'s skill for colour $k$;
- a delivery is worth +1;
- a catch is worth +4 and a breach costs −4, so one defence is a swing of 8.

**Why this is an allocation problem.** The value of a robot's choice depends on what its teammates choose:
- **Colour.** Picking the colour of one's best skill instead of a random one is worth up to
  $10\,(\max_k c_{i,k}-\bar c_i)$ per pick-up, about +2 on average with test skills (Research log §2.4). The best
  colour for the team is not always the best colour for each robot: two robots with the same best colour compete for
  the same two resources.
- **Resources.** There are 2 resources of each colour (Research log §2.1). Two robots that head for the same resource
  waste one trip.
- **The invader.** If nobody goes, the team loses 4. If everyone goes, the team stops collecting. The right number of
  interceptors is usually one, and the right one is the robot that can reach the intercept point first.

Each of these is a decision about *who does what*, and each is coupled: a good choice for one robot depends on the
choices of the others. This coupling is what separates the problem from five independent foraging problems.

**What makes it hard.** Three constraints act together (Research log §2.6, §3.2):
1. **Partial observation.** In mode A a robot sees every entity within 0.65 m (0.1 L). An invader moving at 0.05 sim
   per step enters a standing robot's disc only about 4 to 5 steps before it reaches that robot (Research log §3.2).
   Most of the arena is unseen by most robots most of the time.
2. **A bad radio.** Messages reach only teammates within 2.6 m. Each directed message is dropped with a probability
   drawn per episode from $U(0, 0.3)$, and every message of an episode is delayed by 0, 1 or 2 steps (Research log
   §2.6). On the S5 test set the mean loss is 0.149 and the mean delay 1.01 steps.
3. **Decentralised execution.** At test time each robot acts on its own observations and the messages it received.
   The global state is available only to the mixer during training (CTDE; Research log §4.2). Training sees team
   sizes 3 to 5; the test sets add unseen skills and speeds (Research log §2.3, §2.5).

**Two deficits, not one.** It helps to separate two reasons why a decentralised team scores less than an omniscient
one:
- an **information deficit**: the robot does not know where things are (a resource beyond its disc, the invader at the
  edge of the arena);
- a **coordination deficit**: the robots know enough, but their choices are jointly inconsistent (two of them on the
  same resource, nobody on the invader).

Communication of observations attacks the first. An agreed plan attacks the second. The early 3-seed results already
pointed to the first as the larger one: full observation alone (A-QMIX-full − A-QMIX) was worth +39.0 (Welch
p = 0.047), and the gap between DyCon and COPA came mostly from picking the right colour and from seeing the invader
early, that is, from information about places nobody on the team was looking at (Research log §10.5, §12.1). The
radius results confirm it on 12 seeds: v4 with a radius of 0.2 L instead of 0.1 L scores 154.8 ± 3.2 against
134.1 ± 14.7, +20.7 (Welch p = 0.0004; `results/2026-12-13_final_compare/data/FINDINGS.txt` item 6, was
`r_evals/final_compare_20261213/FINDINGS.txt`). No consensus variant has produced an effect of that size (§1.5).

### 1.2 What "just communication" means here: the baselines

The comparison needs baselines that communicate but do not agree. The project has three kinds.

**A-QMIX (no communication).** COPA's attention encoder over the robot's own disc, a GRU, and a Q-head, trained with
the monotonic A-QMIX mixer (Research log §5). Upstream COPA returns the attention feature, not the GRU output, as the
next hidden state, so stock A-QMIX has a one-step memory (Research log §4.4, §5). It is the floor.

**The fair A-QMIX baselines: memory, map and radio as observation tokens** (`dycon4/aqmix_comm.py:1-22`; Part 4,
`docs/ALGORITHMS.md` §9). The same paradigm as A-QMIX (independent $Q_i$, QMIX mixer, TD only), with three switches:
- `tr_AQ_gru`: a GRU state carried over the whole episode, trained in DyCon's learner, which replays the stored state;
- `tr_AQ_mem`: plus the robot's own v4 map (remembered resources, predicted invader, "taken" facts) as 8 extra tokens;
- `tr_AQ_comm`: plus v4's radio. Every robot sends its id, its characteristics $c$ and $\psi$ = [position; held
  colour; map] (46 numbers, no plan rows) over the same channel (K = 3 rounds, range, loss, delay). The receiver merges
  the maps (freshest entry wins) and gets one teammate token [position, held colour, $c - 0.5$] per sender it heard.
  `+AQMIX_memComm` is the same arm on 12 seeds (its first 5 seeds are `tr_AQ_comm`'s; both tables list 113.1, 122.7,
  134.0, 129.0, 120.3 for seeds 1001 to 1009).
- `tr_AQF_mem`, `tr_AQF_comm`: the same with the global mask $M^\ast$ (every entity visible): oracles.

`tr_AQ_comm` has **almost the same information as DyCon v4**: the same map rule, the same merged maps, the same teammate
positions, held colours and characteristics. One difference favours it: its agents also receive their **own skills**, which
v4's encoder does not. What it lacks is a plan, a consensus and the target decoding. So
v4 − `tr_AQ_comm` measures what the plan layer adds beyond the information (`docs/ALGORITHMS.md` §9, "How to read
the comparison"). Its message is smaller: $4\cdot K\cdot\sum_i(1+4+46) = 3060$ bytes per step for 5 robots, against
$4\cdot 3\cdot 5\cdot 76 = 4560$ for v4 (`docs/ALGORITHMS.md` §7.2, §9).

**COPA (communication from an omniscient coach).** A coach sees the full state and every robot's skills, and every 4
steps broadcasts a 128-number strategy $z_i$ to each robot over a perfect channel with no range limit; the robot's
Q-head reads $[g_i; z_i]$ (Research log §6). This is communication in the strongest sense: a centralised planner's
instructions. It is not allowed under the constraints of §1.1 (it needs the global state at execution and a perfect
downlink), so it is the **upper bound**, not a competitor. Measured downlink: 658 bytes per step on S5 (Research
log §6).

**Why communication alone might not be enough** (the hypothesis that motivated DyCon):
1. **Shared observations do not break symmetry.** Two robots with the same merged map, similar skills and the same
   trained policy tend to pick the same best resource. To avoid the collision, each must know what the other *will
   do*, not what it *sees*. Observations are about the world; a plan is about intentions.
2. **Implicit coordination must be learned from the team reward alone.** In `tr_AQ_comm` the Q-head must learn, from
   the TD error through the mixer, how to turn teammate tokens into a non-conflicting choice. Nothing in the
   architecture says "if a teammate is closer to this resource, take the other one".
3. **Views diverge under loss and delay.** Implicit coordination works when everybody reasons from the same picture.
   Over a lossy, delayed radio the robots' maps differ, so identical policies on different inputs can still conflict.

### 1.3 What consensus adds

DyCon replaces the coach with an agreement among the robots. In v4 (Part 4, Research log §7, `docs/ALGORITHMS.md` §7)
each robot holds a copy of an $N\times 5$ plan over five **named jobs** (harvest red, green, blue, intercept, scout),
exchanges it with its radio neighbours for K = 3 rounds per step, and averages the copies. Each robot then decodes the
plan into one target with a fixed rule (`dycon4/tasks.py:275`, `decode_targets`): robots agreed on the same harvest
colour are matched to that colour's resources by greedy nearest pairs, the interceptor goes to the invader's position
one step ahead, and scouts spread on a guard ring. The Q-head reads the own job and the decoded target; shared
information reaches the action **only** through them (`dycon4/agent.py:15-16`).

What this is meant to add over communication alone:

1. **An explicit, agreed team plan.** If every robot holds the same plan, every robot can run the same decoding rule
   and reach the same assignment of resources, with no message about the assignment itself (worked example:
   `docs/ALGORITHMS.md` §7.1, step 7). This is how symmetry is broken: by a shared rule applied to shared beliefs about
   intentions, not by each robot's private guess.
2. **Decodability and interpretability.** A plan over named jobs can be read, logged and checked. The project uses
   this: the strategy matrix and the homogeneity measure count how often free robots head for the same target
   (Research log §16.4, §23.4). A learned message vector (COPA's $z_i$, a teammate token) cannot be read this way.
3. **Robustness by held state.** A plan copy and a map are *held* between steps, with ages and expiry (Research log
   §7.5). A lost message leaves the last agreed state in place, instead of removing an input the Q-head depends on.
   §1.5.5 shows this effect is real in the files.
4. **A place where a guarantee can live.** "The team agrees" is a property that can be proven for a fixed rule under
   stated assumptions (v4.3, §1.7). Nothing comparable can be said of a learned message channel.

What consensus does **not** add:
- **Information.** The plan is computed from what the robots already exchange (maps, positions, skills). It cannot
  see the invader that nobody sees.
- **Bandwidth savings.** v4's message is larger than `tr_AQ_comm`'s (4560 against 3060 bytes per step, §1.2) and
  several times COPA's measured downlink (v4 measured 4524 bytes per step on 3 seeds, Research log §23.2,
  against COPA's 658, Research log §6).

### 1.4 Why the agreement is learned, and which part of it

**What has to be decided.** For each pair (robot $j$, job $t$) the team needs a score: how good is it that $j$ does
$t$ now? The right score depends on $j$'s skill for the colour, its distance to the nearest known resource of that
colour, how old that information is, whether $j$ is carrying, whether the invader is known and how fast $j$ is, and on
how the reward weighs collection (10 c), delivery (+1) and defence (±4). The v4 scorer sees 12 such features per job
(`dycon4/tasks.py:235`, `proposal_features`; table in `docs/ALGORITHMS.md` §7.1, step 4).

**Why not hand-code the scores.** A hand-written utility needs exactly the task knowledge the method should not need:
the trade-off between a skilled far pick-up and an unskilled near one, or between collecting and guarding, depends on
the reward weights, the arena size, the invader speed and the team size. Learning the scores from the reward (through
the critic) makes the same architecture usable when those numbers change. This is the "learned" in DyCon.

**But learning from TD alone was not enough.** The first v4 campaign collapsed to "scout" for every robot: TD alone
never rewards choosing a better job (`docs/ALGORITHMS.md:642`). v4 therefore adds a value-guided job loss: for each
available job the target it would give is decoded, the detached critic scores it, and the robot's plan row is pulled
towards the critic's soft-best job ($\mathcal L_{job}$, `docs/ALGORITHMS.md` §7.2). So the proposals are learned **from
the critic's values**, which are learned from the reward. This is the precise sense in which "the agreement is
learned".

**What the project learned about learning too much.** Three attempts let the network also learn what the jobs *mean*:
- **v2, latent roles** (3 unnamed roles, learned proposals, learned averaging): in the new training the role entropy
  stayed at ln 3 in every seed; the plan ran but carried no information (Research log §10.4). In the old training the
  plans sharpened but the roles were not spread across the team (team role entropy 0.575 of 1.10), and the result
  equalled A-QMIX (Research log §10.4).
- **v5, task-agnostic jobs** (EB: "serve map slot k"; FL: unnamed jobs with a learned pointer; Research log §16):
  the reward matched v4 (FL 140.2 ± 15.4 on 12 seeds, +6.1, p = 0.332; EB 135.1 ± 10.3 on 6 seeds, +1.0, p = 0.867;
  `archive/v5/data/v5fl12_compare_S5.txt`, was `results_v5/v5fl12_compare_S5.txt`), but free robots headed for the
  same target in 0.62 (FL) and 0.53 (EB) of pairs, against 0.18 for v4
  (`results/2026-12-10_plan_homogeneity/data/homogeneity_summary.txt`, was
  `r_evals/plan_homogeneity_20261210/homogeneity_summary.txt`).
- **v4.2 latent** (v4.2's consensus on latent jobs): 132.9 on 3 seeds and failed the homogeneity gate (Research log
  §21, §23.2).

The reading kept since then (Research log §16.4, §21 problem 3): v4's complementarity comes from the hand-coded
matching in `decode_targets`, not from the consensus; jobs with a fixed meaning and a fixed decoding are needed. So the
design that works **learns the scores, not the semantics**: named jobs, a rule-based availability mask and decoding,
and learned proposals.

**Which part of the agreement is learned in each version.**

| Version | Proposals (round 0) | Agreement rounds | Decoding |
|---|---|---|---|
| v4 | learned scorer $g_\theta$ + $\mathcal L_{job}$ | averaging with learned attention weights and a learned local term $f_{loc}$ | fixed rule |
| v4.2 | learned own proposal $\pi_{self}$ and teammate predictions $\pi_{pred}$, with certainty $p$ | max fusion by $p\,\gamma^{age}$ (fixed), plus a **learned response** $\Delta_{self}$ in the middle round | fixed rule |
| v4.3 | as v4.2 | fixed max rule under a total order, **no parameters** | fixed rule |

(v4: `docs/ALGORITHMS.md` §7.1; v4.2: Research log §23.1, `dycon42/agent.py:284`; v4.3: `dycon43/README.md`,
`dycon43/agent.py:37`, `dycon43/consensus.py:40-63`.) The open question is therefore narrower than "is learning
needed": the proposals clearly must be learned (or hand-coded with task knowledge); the question is whether the
*agreement step* must also be learned. §1.7 explains how v4.3 tests this.

### 1.5 The evidence, for and against

The protocol is the same everywhere: S5 test set (5 robots, unseen characteristics), 1000 stored episodes per seed,
greedy policy, best-on-Val checkpoint per seed, reward = mean over seeds of the per-seed means (Research log §11, §15).
Trained arms are compared with Welch's t-test on seed means, or with a paired t-test when the seeds match. With 6
against 12 seeds only gaps of about 17 points are detectable at 80 % power (Research log §16.2), so "not significant"
below means "not separable with these seeds", not "equal".

#### 1.5.1 Consensus plus communication against communication alone (for)

**5-seed fair campaign** (`ablations/A-QMIX/_tables/data/fair_compare_S5.txt`, was `results_v4/fair_compare_S5.txt`,
section "vs DyCon v4"; Welch vs `tr_A_v4`):

| Rank | Run | What | Seeds | Reward | vs v4 (p) |
|---|---|---|---|---|---|
| 1 | `tr_AQF_mem` | A-QMIX, full view, memory + own map (oracle) | 4 | 177.8 ± 7.3 | +35.3 (0.001) |
| 2 | `tr_COPA1` | COPA | 3 | 168.2 ± 16.9 | +25.7 (0.098) |
| 3 | `tr_AQF_comm` | A-QMIX, full view, memory + map + radio (oracle) | 5 | 166.5 ± 15.3 | +24.0 (0.025) |
| 4 | `tr_COPA2` | COPA | 5 | 162.7 ± 14.4 | +20.2 (0.041) |
| 5 | `tr_AQF1` | A-QMIX-full, stock | 3 | 154.4 ± 18.0 | +11.9 (0.380) |
| 6 | `tr_AQF2` | A-QMIX-full, stock | 5 | 148.5 ± 31.8 | +5.9 (0.711) |
| 7 | `tr_A_v4` | **DyCon v4** | 5 | 142.5 ± 11.4 | — |
| 8 | `tr_A_v4_K0` | v4 trained with no messages (K = 0) | 5 | 133.0 ± 12.3 | −9.6 (0.240) |
| 9 | `tr_A_v4_eps0` | v4 trained with no consensus (ε = 0, no $\mathcal L_{acc}$) | 5 | 128.6 ± 13.2 | −13.9 (0.113) |
| 10 | `tr_AQ_comm` | A-QMIX + memory + map + radio | 5 | 123.8 ± 8.0 | −18.7 (0.019) |
| 11 | `tr_AQ_mem` | A-QMIX + memory + own map | 5 | 122.9 ± 22.5 | −19.6 (0.133) |
| 12 | `tr_AQMIX1` | A-QMIX, stock | 10 | 113.8 ± 14.0 | −28.8 (0.002) |
| 13 | `tr_AQMIX2` | A-QMIX, stock | 5 | 111.3 ± 12.2 | −31.2 (0.003) |
| 14 | `tr_AQ_gru` | A-QMIX + carried memory | 5 | 109.1 ± 5.1 | −33.4 (0.001) |

`tr_AQF_mem` excludes one collapsed seed (1003, 29.6; user decision 2026-11-30, recorded in the same file).

**12 seeds, all kept** (`ablations/v4/noplanQ/data/noplanq_compare_S5.txt`, was `results_v4/noplanq_compare_S5.txt`,
"All seeds"; COPA and v4.2 from `results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt`, was
`results_v42/v42_12_compare_S5.txt`; Welch vs `+v4A_std`):

| Rank | Run | What | Seeds | Reward | vs v4 (p) |
|---|---|---|---|---|---|
| 1 | `+COPA_std` | COPA | 12 | 164.9 ± 14.6 | +30.8 (< 0.001) |
| 2 | `+v42A` | DyCon v4.2 | 12 | 144.6 ± 10.2 | +10.6 (0.054; paired 0.023, §1.5.4) |
| 3 | `+v4A_std` | **DyCon v4** | 12 | 134.1 ± 14.7 | — |
| 4 | `+v4A_noCons` | v4 without consensus (ε = 0) | 12 | 130.0 ± 11.2 | −4.1 (0.453) |
| 5 | `+AQMIX_memComm` | A-QMIX + memory + map + radio | 12 | 125.3 ± 6.7 | −8.8 (0.079) |
| 6 | `tr_A_v4_auxQ` | plan seen only by an auxiliary critic | 6 | 117.4 ± 3.7 | −16.6 (0.003) |
| 7 | `tr_A_v4_noplanQ` | plan not an input of the Q-head | 6 | 114.7 ± 21.4 | −19.4 (0.083) |
| 8 | `+AQMIX_std` | A-QMIX, stock | 12 | 113.0 ± 13.0 | −21.1 (0.001) |

(`tr_A_v4_auxQ` from `ablations/v4/auxQ/data/auxq_compare_S5.txt`, was `results_v4/auxq_compare_S5.txt`. The same
12-seed table also lists `+mag1A`, 153.0 ± 11.6; the Mag line is outside this part's argument and is recorded in
Research log §19 and §22.)

What these tables support:
- **v4 is ahead of communication alone; on all 12 seeds the gain is borderline.** On the 5-seed campaign v4 is +18.7 above `tr_AQ_comm`
  (p = 0.019). On the 6 seeds 1001 to 1011 v4 is +19.2 above `+AQMIX_memComm` (p = 0.005); with the outlier rule it is
  +10.8 (p = 0.022); on all 12 seeds it is +8.8 (p = 0.079) (`noplanq_compare_S5.txt`, all three sections).
- **v4.2 beats communication alone clearly:** +19.3 above `+AQMIX_memComm` on the same 12 seeds (95 % interval 12.4 to 26.3,
  paired p = 0.0001, higher on 11 of 12). This is the strongest result for the explicit plan. It says nothing about the
  exchange of claims, because v4.2 without the exchange is as good (§1.5.4).
- **Where the difference lies: collection, not defence.** On all 12 seeds v4 collects 20.5 resources and delivers
  18.6 per episode, against 17.0 and 15.4 for `+AQMIX_memComm`; catches (4.6 against 4.3) and breaches (1.5 against
  1.8) are closer (`noplanq_compare_S5.txt`, "All seeds"). This is where an allocation layer should act: on which
  resource each robot goes for.
- **The gain over A-QMIX is solid** (+21.1, p = 0.001, 12 seeds); Research log §15 judges it "solid".

What they do **not** support:
- **The gain over communication alone is not the consensus.** `+v4A_noCons` keeps the jobs, the proposals for every
  teammate, the map exchange and the decoding; only the averaging (and $\mathcal L_{acc}$) is removed, so "each agent
  then decodes its target from its own guesses of its teammates' jobs" (`dycon4/config/v4_eps0.yaml:1-4`). It collects
  19.6 resources, close to v4's 20.5 and well above `+AQMIX_memComm`'s 17.0. So most of v4's advantage over
  `+AQMIX_memComm` is present without any agreement.
- **Under full observation, no coordinator is needed.** The two best arms of the 5-seed campaign are A-QMIX-full with a
  carried memory and map (177.8) and with the radio as well (166.5); neither has a plan or a coach; 177.8 is above both
  COPA runs and 166.5 lies between them (`tr_COPA1` 168.2 on 3 seeds, `tr_COPA2` 162.7;
  `ablations/A-QMIX/_tables/data/fair_compare_S5.txt`, was `results_v4/fair_compare_S5.txt`). When every robot sees everything and remembers it, the shared value function learns to
  coordinate implicitly. The coordination deficit of §1.1 is therefore mostly a consequence of the information
  deficit.
- **Much of v4's gain needs no radio at all.** v4 trained with no messages (`tr_A_v4_K0`, 133.0) is +19.2 above stock
  A-QMIX (p = 0.024) (`ablations/v4/_tables/data/consensus_vs_comm_S5.txt`, was
  `results_v4/consensus_vs_comm_S5.txt`). It is also above `tr_AQ_mem` (122.9), which has the same memory and own
  map but no job layer (133.0 against 122.9 in the table above); that pair has not been tested.

#### 1.5.2 Isolating the consensus in v4 (mostly against)

**Training ablations** (`ablations/v4/_tables/data/consensus_vs_comm_S5.txt`, was
`results_v4/consensus_vs_comm_S5.txt`; 5 seeds per arm, Welch):

| Effect | Comparison | Difference | p |
|---|---|---|---|
| consensus | full − no consensus (`tr_A_v4` − `tr_A_v4_eps0`) | +13.9 | 0.113 |
| communication | no consensus − no messages (`tr_A_v4_eps0` − `tr_A_v4_K0`) | −4.3 | 0.605 |
| total | full − no messages | +9.6 | 0.240 |

The file's verdict: "NOT SEPARABLE with these seeds". The 12-seed extension (`+v4A_noCons`) shrank the consensus
effect to −4.1 (p = 0.453) on all seeds. With the outlier rule it became −12.1 (p = 0.017), but Research log §15 notes
that the rule removed v4's two worst seeds and the no-consensus run's two best, and keeps the verdict "consensus itself
helps: not established". On the same 6 seeds it is −13.1 (p = 0.075) (`noplanq_compare_S5.txt`). The one consistent
sign is in defence: without consensus v4 catches 4.2 and lets through 1.8 invaders per episode, against 4.6 and 1.5
(12 seeds, all kept; Research log §15).

**Test-time knockouts on the trained v4** (same checkpoints, paired; `ablations/v4/_tables/data/robustness_S5.txt`,
was `results_v4/robustness_S5.txt`, and `results/2026-12-13_final_compare/data/FINDINGS.txt`, was
`r_evals/final_compare_20261213/FINDINGS.txt`, items 11 and 16):

| Knockout on trained `tr_A_v4` (5 seeds) | Change | 95 % CI | p |
|---|---|---|---|
| no messages at all (K = 0) | −6.15 | [−9.46, −2.84] | 0.0067 |
| no averaging (ε = 0), messages kept | −2.54 | [−3.60, −1.49] | 0.0026 |
| received maps not merged | −0.5 | — | — |

The averaging is a real but small part of what the messages carry: the file's "consensus share" is
−2.5 / −6.2 = 41 % for v4 in mode A (and 17 % in mode B). Both are a few points on a base of 142.5.

#### 1.5.3 The plan as an input and as a training signal (for the plan, not for the agreement)

`tr_A_v4_noplanQ` (Research log §17; `dycon4/agent_noplan.py`) keeps the plan and its losses but removes it from the
Q-head and the GRU; the own map enters the encoder as tokens instead. The plan collapsed to "scout" within 0.4 M
steps, and the reward fell to 114.7 ± 21.4, −19.4 on all seeds (p = 0.083) and −28.6 on the same 6 seeds (p = 0.021),
the level of the A-QMIX memory baselines (`noplanq_compare_S5.txt`). `tr_A_v4_auxQ` (Research log §18) acts like
noplanQ but trains an auxiliary plan-aware critic with $\mathcal L_{job}$: 117.4 ± 3.7, −16.6 against v4 (p = 0.003)
and +2.8 against noplanQ (p = 0.767) (`ablations/v4/auxQ/data/auxq_compare_S5.txt`, was
`results_v4/auxq_compare_S5.txt`).

Reading (Research log §21, problem 1): the agents must **see** the decoded job and target while they learn; the
training signal $\mathcal L_{job}$ alone does not recover v4. This is evidence for the *plan as a structured input*
(a named job and a concrete target), not for the agreement: noplanQ and auxQ still run the consensus.

**Test-time plan knockouts** (`results/2026-12-10_plan_knockout/data/knockout_summary.txt`, was
`r_evals/plan_knockout_20261210/knockout_summary.txt`; seeds 1001 to 1011, paired over the same checkpoints):

| Knockout | v4 (base 143.2) | v5 FL (base 138.4) |
|---|---|---|
| target features τ = 0 | −4.9 (p = 0.034), −3 % | −3.6 (p = 0.033), −3 % |
| job vector z uniform | −0.1 (p = 0.702), −0 % | −2.5 (p = 0.017), −2 % |
| both | −5.2 (p = 0.040), −4 % | −6.5 (p = 0.004), −5 % |

**This is the strongest evidence against the plan channel at deployment.** A trained v4 keeps about 95 % of its
reward without the job vector and the target. The job vector itself is unused (−0.1); what the policy reads is the
decoded target τ, the output of the hand-coded matching. Most of the reward sits in the encoder, the GRU and the map
(Research log §16.3).

What this implies, taken with noplanQ: **the plan matters mainly during training**. It gives the learner a concrete
target to go to, which shapes the encoder and the GRU; once trained, the core policy has internalised most of it.
A consensus that only matters as a scaffold for learning is a weaker claim than "the team acts on an agreed plan". It
also means that the agreement, as opposed to the plan, has a small budget to be worth anything: at most the 2.5 points
of the ε = 0 knockout in a trained v4.

#### 1.5.4 v4.2: belief-row claims, max fusion, teammates' intentions in the critic

v4.2 (Research log §23, Part 4) keeps v4's jobs, map and decoding, and replaces the averaged plan with a claim per
agent (job, certainty, claimant, age), fused by the maximum certainty, with a learned response $\Delta_{self}$ in the
middle round and an attention over the teammates' claims ("ctx") in the Q-head.

**Against v4, paired on the same seeds:**
- 6 seeds: 150.7 against 143.2, +7.5 (sd 13.4, p = 0.230) (`ablations/v4.2/_reference/data/v42_vs_v4_paired.txt`, was
  `results_v42/v42_vs_v4_paired.txt`);
- 12 seeds: 144.6 against 134.1, +10.6 (sd 13.9, p = 0.023) (`results/2026-12-16_v42-seeds12/data/v42_12_vs_v4_paired.txt`,
  was `results_v42/v42_12_vs_v4_paired.txt`). Four of the 12 differences are negative (−1.5, −1.5, −3.8, −3.1); the largest positive ones are
  +31.3, +30.5 and +32.2 (seeds 1003, 1017, 1023), where v4 scored 123.1, 122.8 and 111.5: v4.2 mostly removes v4's
  bad seeds.
- radius 0.2 L, 6 seeds: 155.8 against 155.3, +0.5 (sd 6.0, p = 0.853) (`ablations/v4.2/obs02/data/v42_obs02_paired.txt`,
  was `results_v42/v42_obs02_paired.txt`). With a wider view each robot sees most of what matters, and v4.2's better
  coordination adds nothing measurable (Research log §23.3).

**v4.2 without the claim exchange** (`tr_A_v42_noCons`, `dycon42/config/v42_noCons.yaml`; finished, 6 seeds):

| Rank | Run | Seeds | Reward | Caught / breaches | Collected / delivered |
|---|---|---|---|---|---|
| 1 | `tr_A_v42_noCons` | 6 | 152.6 ± 9.8 | 5.4 / 1.0 | 23.0 / 20.8 |
| 2 | `tr_A_v42` | 6 | 150.7 ± 6.0 | 5.1 / 1.2 | 22.9 / 20.9 |
| 3 | `+v4A_std` (same 6 seeds) | 6 | 143.2 ± 10.3 | 4.9 / 1.3 | 21.7 / 19.8 |

(`ablations/v4.2/noCons/data/v42_noCons_compare_S5.txt`, was `results_v42/v42_noCons_compare_S5.txt`, "Same seeds".)
Paired noCons − v4.2: +1.9 (sd 11.3, p = 0.698, n = 6); the per-seed differences are +17.2, −8.9, +13.1, −10.0, −2.9,
+3.0 (`ablations/v4.2/noCons/data/v42_noCons_paired.txt`, was `results_v42/v42_noCons_paired.txt`).

**What noCons removes, exactly.** The switch zeroes the received claims before the fusion
(`dycon42/agent.py:261-262`). Everything else still runs:
- the radio still carries $\psi$ (position, held colour, map), $c$ and the priority bit, and the maps are still merged
  after every round (`dycon42/config/v42_noCons.yaml:1`, `dycon42/agent.py:279-281`);
- each robot still **predicts** every heard teammate's job with $\pi_{pred}$ from its cached $\psi$ and $c$
  (`dycon42/agent.py:218`, `231`), and these predictions fill the claim table;
- the decoding and the critic's context ctx read that table (`dycon42/agent.py:317-319`), and the response
  $\Delta_{self}$ still runs (`dycon42/agent.py:284`).

(The config comment says "each agent keeps its own proposal"; in the code the teammates' columns are filled by the
robot's own predictions, because `v42.predict_teammates` defaults to true, `dycon42/config/defaults.yaml:25`,
`dycon42/agent.py:231-233`.) So v4.2 noCons is "predict your teammates, do not ask them". The arm that removes the
predictions instead, `noPred` (`dycon42/config/v42_noPred.yaml`), gives −3.1, n.s. (Part 6.15). The result of noCons says that, given merged maps and the
teammates' positions and skills, **a learned model of the teammates is as good as the exchanged claims** on these 6
seeds. The same holds, less clearly, for v4's ε = 0 arm, which decodes from "its own guesses of its teammates' jobs"
(`dycon4/config/v4_eps0.yaml:3-4`).

Two side results in the same campaign point the same way: a learned map merge (`tr_A_v42_lmerge`) replacing the
freshest-wins rule scored 144.5 against 150.7, −6.2 (p = 0.139, n = 6) (`results_v42/v42_lmerge_paired.txt`; produced
after the dry run, so its new path is not listed there; by the layout it should be
`ablations/v4.2/lmerge/data/v42_lmerge_paired.txt`). And v4.2 shares resource targets *more* than v4 (0.32 of
non-carrying pairs against 0.18; `ablations/v4.2/_tables/data/v42_homogeneity.txt`, was
`results_v42/v42_homogeneity.txt`), so its gain over v4 does not come from more complementary targets (Research log
§23.4).

**Update, 2026-12-18, 20:12 JST: v4.2 without map sharing.** The opposite arm of noCons, `tr_A_v42_noMap` (maps not
merged, `v4.share_map: false`; claims still exchanged), finished at 18:59 JST: 138.1 ± 10.4 against 150.7 on the
same 6 seeds, paired −12.6 (sd 14.0, p = 0.077), Welch −12.6 (p = 0.033), lower on 5 of 6 seeds
(`ablations/v4.2/noMap/data/v42_noMap_paired.txt`, by rule; was `results_v42/v42_noMap_paired.txt`, and `v42_noMap_compare_S5.txt`). So cutting the claims costs nothing measurable, while
cutting the map costs about 12 points, significant by Welch but not by the paired test. The information that
v4.2's agents need from each other seems to travel in the map, not in the claims (Part 6.10).

#### 1.5.5 Robustness to the radio (for)

Test-time loss of messages on the trained policies (`ablations/A-QMIX/_tables/data/fair_robustness_S5.txt`, was
`results_v4/fair_robustness_S5.txt`; change of the S5 reward against the same seed's normal evaluation, 5 seeds each,
no test in the file):

| Run | Packet loss 0.3 | 0.6 | 0.9 | No messages (K = 0) |
|---|---|---|---|---|
| `tr_A_v4` (base 142.5) | −0.0 | −0.7 | −2.7 | −6.2 |
| `tr_AQ_comm` (base 123.8) | −0.4 | −0.5 | −6.9 | −19.0 |
| `tr_AQF_comm` (full view) | −0.1 | +1.3 | +2.0 | −0.3 |

With the radio cut, `tr_AQ_comm` loses 19.0 points and v4 loses 6.2; at 90 % loss, 6.9 against 2.7. Every one of the
five `tr_AQ_comm` seeds loses more than 10 points without messages (−10.5 to −31.0), and every v4 seed less than 9
(−3.2 to −8.8). The likely mechanism is the one of §1.3, point 3: v4 acts on held state (its plan copy and its map,
which keep their last values when no message arrives), while `tr_AQ_comm`'s Q-head reads the teammate tokens of this
step directly and gets none. The oracle `tr_AQF_comm` does not care, because it sees its teammates anyway.

This is the clearest advantage of the plan layer in the files, but two caveats apply: no p-value has been computed for
the difference between the two arms' drops, and the held state that protects v4 includes the map, which is not the
consensus (the "nomap" knockout alone costs v4 only −0.5, `robustness_S5.txt`). Whether the *agreement* or just the
*held plan* gives the robustness has not been separated. v4.2 has not been tested this way yet (Research log §23.7,
row 11).

#### 1.5.6 Summary of the evidence

| Claim | Evidence | Verdict |
|---|---|---|
| Information (wider view) is the main lever | radius 0.2 L: +20.7, p = 0.0004 (12 seeds) | solid |
| v4 beats A-QMIX | +21.1, p = 0.001 (12 seeds) | solid |
| v4 beats almost the same information without a plan (`AQ_comm` / `memComm`) | +18.7 (p = 0.019, 5 seeds); +19.2 (p = 0.005, same 6 seeds); +8.8 (p = 0.079, 12 seeds) | borderline on 12 seeds |
| v4.2 beats almost the same information without a plan (`memComm`) | +19.3, paired p = 0.0001 (12 seeds, higher on 11) | solid |
| The agreement itself adds reward in v4 | −4.1 without it (p = 0.45, 12 seeds); −2.54 at test time (p = 0.0026) | not established in training; small at test time |
| The agreement itself adds reward in v4.2 | noCons +1.9 (p = 0.70, 6 seeds) | no measurable effect |
| The shared map adds reward in v4.2 (added 20:12 JST) | noMap −12.6 (paired p = 0.077, Welch p = 0.033, 6 seeds; lower on 5 of 6) | suggestive |
| v4.2 beats v4 | paired +10.6, p = 0.023; Welch p = 0.054; Mann-Whitney p = 0.089 (12 seeds); +0.5, p = 0.85 at 0.2 L | suggestive at 0.1 L; not at 0.2 L |
| The plan matters as an input while learning | noplanQ −28.6 (p = 0.021, same 6 seeds); auxQ ≈ noplanQ | supported |
| The plan matters at deployment | knockouts −5.2 (v4), −6.5 (v5 FL): about 96 % and 95 % kept | only a little |
| A plan layer makes the team robust to radio loss | K = 0: −6.2 (v4) against −19.0 (`AQ_comm`) | likely; not tested, not separated from the map |
| Jobs without fixed meaning give complementary targets | v5 same-target pairs 0.53–0.62 against 0.18 | no |

### 1.6 What this implies

1. **The consensus is not where the reward is.** The robots' perception and memory (the map, the carried GRU) and
   the structured target (named jobs plus fixed decoding) account for most of what v4 and v4.2 gain over A-QMIX. The
   agreement step adds a few points at most, and in v4.2 nothing measurable.
2. **Hypothesis: prediction substitutes for agreement when the observations are shared.** Once the maps are merged and every
   robot knows its teammates' positions, carried items and skills, a learned predictor of their jobs may give a plan that is
   good enough. It is not tested: the arm without claims *and* without predictions was never trained. The plans are also not
   the same: without the exchange the job-conflict rate is 0.478 against 0.262 (same 6 seeds). The claim exchange should
   matter more where the predictions are poor: in the robot's blind spots, after a join or a leave, or with heterogeneous
   robots whose skills are not shared.
3. **The plan's role is a learning scaffold and a deployment safety net.** It makes training work (noplanQ) and it
   keeps the policy working when the radio fails (§1.5.5). Neither role has been shown to require the agents to
   *agree*: a held, locally decoded plan may be enough.
4. **The interpretability argument stands on its own.** Named jobs and claim tables can be read and audited, whatever
   their reward value; the homogeneity and strategy-matrix analyses (Research log §16.4, §23.4) depend on them.
5. **The statistics are the limit.** The consensus effects measured so far (−4.1 to +13.9 in training, +1.9 in
   v4.2) are well inside what 6 to 12 seeds can resolve (about 17 points at 6 against 12 seeds, Research log §16.2).
   A small real effect, of the size of the test-time knockout (about 2.5 points), would need many more seeds to
   confirm.
6. **Conditions not yet tested** where consensus could matter more: the dynamic team sets (D3→5, D5→3, Dvar), where
   joins and leaves change the assignment, and several simultaneous invaders. v4 beats A-QMIX with 2 and 3 invaders
   (+30.0 and +30.4, both p = 0.0028, `FINDINGS.txt` items 12 and 13), but no consensus ablation has been run there,
   and the final evaluations of v4.2 on every set are still to do (Research log §23.7, row 13).

**Related work: agreement by rule.** Consensus-based auctions (CBAA and CBBA; Choi, Brunet and How, IEEE Transactions on
Robotics, 2009) already let robots agree on "who does which task" without a centre: every robot bids its score for a task, and
max-consensus keeps the highest bid. v4.3's rule and the shared values of v4.5 belong to this family. What is new to test here is
the **learned** part: where the scores come from, and whether the negotiation itself can be learned (v4.6).

### 1.7 v4.3: what a fixed rule can say about a learned consensus

**What the existing ablations cannot tell.** v4's ε = 0 and v4.2's noCons both remove the agreement entirely. They
answer "is exchanging plans worth anything", and the answer so far is "not measurably". They cannot answer whether a
*learned* agreement is better than a *fixed* one, because there has never been a fixed agreement to compare with:
- in v4 the averaging weights come from a learned attention and a learned local term $f_{loc}$ (`docs/ALGORITHMS.md`
  §7.1, step 5);
- in v4.2 the middle round re-scores the robot's own job with the learned response $\Delta_{self}$
  (`dycon42/agent.py:284`, `361`), and the fusion scores claims by $p\,\gamma^{age}$ with a tie-break by the route a
  claim came through, so nothing guarantees that the robots end a step with the same table (`docs/ALGORITHMS.md` §15,
  "Why").

**What v4.3 changes** (Part 4; `dycon43/README.md`; `docs/ALGORITHMS.md` §15). Everything learned before the
agreement is kept from v4.2: the own proposal $\pi_{self}$, the teammate predictions $\pi_{pred}$ and their
certainties (round 0, `dycon43/agent.py:69-90`), the critic's context ctx, and the losses
$\mathcal L_{TD}+0.1\,\mathcal L_{job}+0.1\,\mathcal L_{pred}+0.1\,\mathcal L_{int}$. What is removed is the learned
part of the rounds:
- $\Delta_{self}$ is built and then deleted, so every other module keeps v4.2's seeded initialisation
  (`dycon43/agent.py:37`);
- rounds 1 to 3 are a rule with no parameters: every robot sends its whole claim table in every round and keeps, per
  agent column, the maximum under a fixed total order, freshness first, key
  $(-\text{age},\ p,\ \text{priority},\ \text{claimant},\ \text{job})$ (`dycon43/consensus.py:40-63`, called at
  `dycon43/agent.py:115-118`).

**Why a proof becomes possible.** The key contains every field of a claim, so it is a total order, and the maximum
under a total order is associative, commutative and idempotent (a semilattice). If every robot sends in every round,
the receive graph is fixed and undirected, and there is no delay, then after $r$ rounds each robot holds, for every
column, the maximum of the round-0 claims within $r$ hops; after $D \le K = 3$ rounds ($D$ = the diameter of its
connected component) every robot of the component holds the same table (`dycon43/consensus.py:24-33`; full proof in
`docs/ALGORITHMS.md` §15). In particular every robot knows which job each teammate of its component commits to. The
cases outside the assumptions (diameter above 3, a packet lost in a later round, a delayed message) are counted per
step as `diam_gt_K` and `cons_disagree` (`dycon43/consensus.py:77-98`, `dycon43/agent.py:134`), so the run will also
measure how often the radio of §1.1 breaks the guarantee.

**How to read the outcome.** The planned run is `tr_A_v43`, seeds 1001 to 1011, paired against `tr_A_v42`
(`scripts/chain_ablations_20261217.sh`, written to `ablations/v4.3/_reference/data/v43_paired.txt`):

| Outcome | Meaning |
|---|---|
| v4.3 ≈ v4.2 | the agreement need not be learned; what must be learned are the proposals and the predictions. The proven rule can replace the learned one at no cost, with a guarantee and simpler code |
| v4.3 < v4.2 | the learned response $\Delta_{self}$ does something a fixed rule does not (for example, yielding a job to a more suitable teammate) |
| v4.3 > v4.2 | the learned response or the old fusion was harmful (for example, an old claim relayed back beating a fresh proposal, the case that led to freshness first, `dycon43/consensus.py:17-22`). Correction: that relayed-own-claim case was a flaw of v4.3's *first* key and does not arise in v4.2, whose fusion drops a claim when a fresher claim of the same claimant is a candidate (`dycon42/belief.py:49-53`). v4.2's real analogue is a step-old *teammate* claim beating a weaker fresh claim by $p\,\gamma^{age}$ |
| v4.3 against v4.2 noCons (152.6) | an exchange with guaranteed agreement against no exchange at all, with the same learned predictions. It is an indication only: the two runs also differ in the `L_job` target |

**Limits of the test, stated in advance.**
- v4.3 − v4.2 is not a one-variable ablation. Besides removing $\Delta_{self}$, it changes the fusion key (freshness
  first instead of $p\,\gamma^{age}$, no route tie-break) and computes $\mathcal L_{job}$ on the round-0 proposal only
  (`dycon43/agent.py:90`; `docs/ALGORITHMS.md` §15, point 5). A difference can come from any of the three.
- The theorem assumes no delay and no loss after round 0; the channel has a per-episode delay of 0 to 2 steps and a
  loss of up to 0.3 (Research log §2.6). The counters will say how often the assumptions fail; the theorem says nothing
  about those steps.
- With 6 seeds, as for every v4.2 arm, only large differences can be separated (§1.5). A null result will mean "no
  difference large enough to see", which, given §1.5.4, is the expected outcome.

**Outcome (2026-12-27).** v4.3 139.6 ± 12.6 against v4.2 150.7 ± 6.0: paired −11.1, 95 % interval [−24.5, 2.3], p = 0.086,
lower on 5 of 6 seeds. Against v4.2 `noCons` (152.6) it is 13.0 lower. No row of the table above is confirmed: the difference
points to "v4.3 < v4.2" but is not significant, and one seed (1009, −34.1) carries much of it. Against the 12-seed mean of v4.2
(144.6) the gap is −5.0 (Welch p = 0.42). The guarantee itself is active only without message delay (Part 7.4, item 2).

---

## Part 2. Design-choice taxonomy

This part lists every design element of the environment, the observations, the communication, the consensus, the
networks, the losses, the training and the evaluation. Each element gets exactly one of four classes. The purpose is
to make clear, for each element, **who decided it and on what grounds**, so that a result can be read correctly: a
number measured under a USER CHOICE is a property of that setting, a TUNABLE has a range in which the result may move,
a REQUISITE cannot be removed without breaking the method, and a RESTRICTION is a limit whose cost the results carry.

### 2.1 How to read this part

**The four classes.**

| Class | Meaning | What the row gives |
|---|---|---|
| **USER CHOICE** | Decided by the user (or fixed by the project brief, which the user wrote), not tuned on data | the value, its file:line, and why it was chosen |
| **TUNABLE** | A hyperparameter or switch that can be the subject of an ablation | the current value and file:line, the range tried, the result if it was ablated (with its file), or "not ablated" |
| **REQUISITE** | Needed for the method to work at all | why it is needed, and the evidence (a result, a proof or a code check) |
| **RESTRICTION** | A limit imposed by the task, the hardware or a design decision | why it exists and what it costs |

**Rules used for the classification.**
- **Exactly one class per row.** When the same element plays different parts in different methods, it gets one row per
  method. Example: the number of rounds $K$ is TUNABLE in v4 and v4.2, but in v4.3 the condition "component diameter
  $\le K$" is a REQUISITE of the theorem, and the value $K = 3$ itself is a USER CHOICE (§2.5).
- **Brief values are USER CHOICE unless they were ablated.** The configuration's own rule (`dycon/config/dycon.yaml:4-8`)
  is that every value fixed by the brief is used as given, and every value not fixed by it lives in `assumptions:` and
  "may be tuned on the Val set only". A brief value that was later varied in an ablation (the observation radius, $K$)
  is classed TUNABLE, because its result now has a measured range.
- **"Not ablated" is stated explicitly.** A TUNABLE without an ablation is a value that was never tested; §2.12 collects
  them as candidates for Part 6 and Part 7.
- **Evidence.** Every number comes from a result file. Paths follow the new layout of the reorganisation dry run
  (`scripts/oneoff/reorganize_20261217_dryrun.txt`), with the old path in parentheses. Statistics are those of the
  source file: Welch's t-test on seed means when the seed sets differ, a paired t-test on the same seeds otherwise
  (`dycon4/compare.py:62-71`, `dycon4/final_report.py:105-129`). Old report content is cited as "Research log §N".

**Abbreviations used in the evidence column.** "v4 (12 seeds)" = `+v4A_std`, 134.1 ± 14.7 on S5
(`results/2026-12-06_seeds12/data/seeds12_compare_S5.txt`, was `results_v4/seeds12_compare_S5.txt`). "v4 (5 seeds)" =
`tr_A_v4`, 142.5 ± 11.4 (`ablations/v4/_tables/data/compare_S5.txt`, was `results_v4/compare_S5.txt`). "v4 (3 seeds)" =
`tr_A_v4` on seeds 1001 / 1005 / 1007, 148.4 ± 4.3 (`ablations/v4/_tables/data/mem_compare_S5.txt`, was
`results_v4/mem_compare_S5.txt`). "v4.2 (6 seeds)" = `tr_A_v42`, 150.7 on seeds 1001–1011
(`ablations/v4.2/_reference/data/v42_vs_v4_paired.txt`, was `results_v42/v42_vs_v4_paired.txt`). All rewards are S5,
best-on-Val checkpoint, 1000 stored episodes per seed.

---

### 2.2 Environment and task

| # | Element | Class | Value and source | Why, cost, evidence |
|---|---|---|---|---|
| E1 | Task and reward | USER CHOICE | COPA's `mpe84` scenario and reward, unmodified (Research log §2, §2.4) | Kept identical to COPA so that the comparison with the baselines is fair. Consequence: pick-ups dominate the return (about 80 % in S5, Research log §2.4) and a defence is a swing of 8 (+4 catch instead of −4 breach). |
| E2 | Arena side | USER CHOICE | $L$ = 6.5 m (`dycon/config/dycon.yaml:26`, brief); $L_{sim}$ = 2.0 (`:304`) | $L_{sim} = 2$ makes the brief's $\rho_o = 0.1L$ equal to COPA's `observable_range` 0.2 (comment at `:304`), so COPA's code runs unchanged. |
| E3 | Episode length | USER CHOICE | 145 steps (`:29`, brief) | Brief value. An unstopped invader needs about 17–26 steps to reach home, so an episode sees about 5–7 invaders (Research log §2.1). |
| E4 | Action set | USER CHOICE | 5 discrete forces (`:32`, brief) | Brief value; MPE's no-op / ±x / ±y. |
| E5 | Entities | USER CHOICE | home, 6 resources (2 per colour), 1 invader walking 0.05 sim per step straight home (Research log §2.1) | COPA's scenario. The straight, constant-speed invader is what makes v4's rule-based invader prediction exact (J6). |
| E6 | Agent slots | RESTRICTION | $N$ = 6 (`:30`) | "Largest team in any set: 6, Dvar". Cost: no reported set has more than 6 agents; the dashboard's 8-slot "large team" view (`:259`) is visual only. Every per-agent tensor is sized by $N$. |
| E7 | Training team distribution | USER CHOICE | fixed team per episode, $n \sim U\{3,4,5\}$, no joins or leaves (`:33-34`, `:240`); brief: $n \in [2,4]$ with events in half the episodes | The user's choice (comments at `:33-34`). Cost: the join / leave path (joiner memory, row expiry, map hand-over) is never trained; only the test sets D3to5, D5to3 and Dvar exercise it (`:230-232`). |
| E8 | Robot characteristics | USER CHOICE | training skills $\{0.1, 0.5, 0.9\}$, speeds $\{0.3, 0.5, 0.7\}$; test $U[0.1, 0.9]$ and $U[0.2, 0.8]$ (`:37-40`, brief) | Test characteristics are never seen in training, so S5 measures generalisation to new robots (Research log §2.3). |
| E9 | One invader at a time | RESTRICTION | `env.n_invaders: 1` (`:31`, COPA's value) | Training and S5 have one invader. Several invaders exist only in the evaluation sets S5_inv2 / S5_inv3, mode A only (`dycon/env/dynamic_env.py:203-207`). The map's single invader slot (J9) and the mode-B refusal (O5) follow from it. |
| E10 | Agents can overlap | RESTRICTION | MPE soft contact: a contact force, not a hard constraint (`copa/multiagent-particle-envs/multiagent/core.py:4`, `:139-140`) | Inherited from MPE. Agents can pass through each other, which a real robot cannot. Logged as an open problem (`docs/CHANGELOG.md:132`); its effect on the reward has not been measured. |
| E11 | Start positions | USER CHOICE | evenly spaced on a circle of radius 0.12 around home (`:204`, inherited from COPA) | Kept identical to COPA (`:192-194`). All agents start inside one radio component (radius 0.12 ≪ $r_c$ = 0.8), so the first steps always satisfy v4.3's diameter condition for teams of at most 4 (§2.10). |

**Reading.** The environment is COPA's, on purpose: every method is measured on the same reward and dynamics, and the
DyCon variants differ from the baselines only in what an agent knows and how it coordinates. The two RESTRICTIONS that
matter most for the results are E7 (the team never changes in training) and E9 (one invader), because they bound what
the dynamic and multi-invader test sets can show.

---

### 2.3 Observations and sensing

| # | Element | Class | Value and source | Why, cost, evidence |
|---|---|---|---|---|
| O1 | Observation radius (mode A) | TUNABLE | $\rho_o = 0.1L$ = 0.65 m (`dycon/config/dycon.yaml:27`, brief) | **Ablated.** v4, 3 seeds, Welch vs v4 (3 seeds, 148.4): 0.2 L 156.6 (+8.3, p = 0.071); 0.5 L 144.2 (−4.2, p = 0.431); unlimited 116.9 (−31.4, p = 0.100) (`ablations/v4/_tables/data/obs_compare_S5.txt`, was `results_v4/obs_compare_S5.txt`). v4, 12 seeds: 0.2 L 154.8 vs 134.1 (+20.7, Welch p < 0.001) (`results/2026-12-06_seeds12/data/seeds12_compare_S5.txt`). v4.2, 6 seeds: 0.2 L 155.8 vs 150.7 at 0.1 L (paired +5.0, p = 0.153), and equal to v4 at 0.2 L (paired +0.5, p = 0.853) (`ablations/v4.2/obs02/data/v42_obs02_paired.txt`, was `results_v42/v42_obs02_paired.txt`). 0.1 L is kept as the default because it is the brief's value and the regime in which the agents must rely on messages (Research log §23.3). |
| O2 | Common global frame | REQUISITE | mode A: absolute coordinates (Research log §3.2); mode B: global only with `--ego` (`:67-71`) | The explicit map is merged entry by entry across agents (`dycon4/tasks.py: merge`, line 178); positions from two agents can only be compared if they are in one frame. Hence every mode-B DyCon run here uses `--ego`, which assumes each robot knows its own pose (Research log §3.3). |
| O3 | Locality of the agent's inputs | REQUISITE | `LOCAL_KEYS` (`dycon/modules/agent.py:46-49`); v4.2 refuses any other key (`dycon42/agent.py:185`) | Decentralised execution is the method's premise: no agent may read the global state when it acts. `tests/test_dycon_leak.py` perturbs every global key and checks that actions stay bit-identical (Research log §3.4). Without it DyCon would be a centralised method like COPA. |
| O4 | Own characteristics in the encoder (v4, v4.2, v4.3) | USER CHOICE | `v4.c_in_encoder: false` (`dycon4/config/defaults.yaml:5`) | User, 2026-11-25: $c$ enters the plan only (scorer, keys, messages), the encoder gets zeros. Why: the job choice is where a skill matters; keeping $c$ out of $e_i$, $h_i$ and the Q-head makes "who should harvest which colour" a plan decision. Not ablated (`true` is the documented ablation). **Correction (2026-12-23):** in v4.2, v4.3 and v4.4 nothing else gives an agent its own skills for its own decision; open problem 30, §7.3.8. |
| O5 | Mode B for v4.2 and v4.3 | RESTRICTION | refused: `dycon42/agent.py:431-432` (v4.3 inherits the check through the v4.2 constructor, `dycon43/agent.py:36`, `dycon42/agent.py:77`) | Only mode A is implemented. Cost: test 10 of Research log §23.7 (mode B for v4.2) cannot run without new code. Mode B with several invaders is refused for every method (`dycon/env/dynamic_env.py:204-205`). |
| O6 | Mode-B cone geometry | TUNABLE | 120°, length for equal area with the 0.1 L disc = 1.126 m (`:55-56`, `:350`) | **Ablated** for v4, 3 seeds, Welch vs `tr_Bego_v4` (113.1): 120° × 3.25 m 135.9 (+22.8, p = 0.011); 120° × 2 m 133.8 (+20.6, p = 0.002); 60° 115.6 (p = 0.364); 90° 114.3 (p = 0.704); 30° 111.1 (p = 0.455) (`ablations/v4/_tables/data/obs_compare_S5.txt`). 12 seeds: mode B 116.9 vs mode A 134.1 (Welch p = 0.002) (`ablations/v4/_tables/data/v4abl_compare_S5.txt`, was `results_v4/v4abl_compare_S5.txt`). |
| O7 | Mode-B sensor noise | USER CHOICE | always on: $p_d \sim U(0.7, 1)$, $\sigma \sim U(0, 0.05L)$, perception delay 1–2 steps, tracks 5 steps (`:57-62`, `:310-312`) | User decision: "there is no flag to switch it off" (`:58`). Why: mode B models a real onboard sensor. Cost: the 1–2 step delay is the likely cause of mode B's weak defence (caught 55 % once seen against 79 % in mode A, Research log §9.3). |

---

### 2.4 Communication channel and messages

| # | Element | Class | Value and source | Why, cost, evidence |
|---|---|---|---|---|
| C1 | Radio range | USER CHOICE | $r_c = 0.4L$ = 0.8 sim = 2.6 m (`dycon/config/dycon.yaml:28`, brief) | Brief value. Not ablated. It decides the communication graph and therefore whether v4.3's diameter condition holds (§2.10): the arena diagonal is $2\sqrt2 \approx 2.83$ sim, so two agents can be out of range of each other. |
| C2 | Packet loss and delay | USER CHOICE | per episode, loss $p \sim U(0, 0.3)$, delay $d \in \{0,1,2\}$ steps (`:46-47`, brief; drawn in `dycon/env/scenario.py:266-267`) | Brief values; they make the radio realistic. Every directed message of every round is dropped independently (Research log §2.6). **Test-time stress** on trained v4 (5 seeds, change of S5 reward): loss 0.3 / 0.6 / 0.9 gives −0.0 / −0.7 / −2.7 (`ablations/v4/_tables/data/robustness_S5.txt`, was `results_v4/robustness_S5.txt`). Cost for v4.3: both loss and delay lie outside its theorem's assumptions (§2.10). |
| C3 | v4 message content | USER CHOICE | per round: id, $c_l$ (4), ψ = [position 2; held colour 4; map 8 × 5] (46, `dycon4/config/v4.yaml:10`), plan rows | v4's design: ψ is an explicit, rule-based map instead of v2's learned 8-number summary. Cost: about 4560 bytes per step for 5 agents, 2.7× v2 (`docs/ALGORITHMS.md:659`). |
| C4 | v4.2 / v4.3 message content | USER CHOICE | $c_i$ (4) + ψ (47 = v4's 46 + a per-step priority, `dycon42/config/v42.yaml:22`) + the claim row (3 per known agent) + alive = 67 numbers, + $\pi^*_i$ (5) in the last round (`docs/ALGORITHMS.md:895-896`) | The claim (job, certainty, claimant) replaces v4's 5 logits per row. The priority is a per-step random number from a seed in the state (`dycon43/agent.py:63`); it breaks ties in v4.2's fusion and is the third key of v4.3's order. `d_psi` must be 47 (`dycon42/agent.py:443-444`). |
| C5 | Map sharing rule | TUNABLE | `v4.share_map: true` (`dycon4/config/defaults.yaml:7`), freshest entry wins, received invader advanced by the delay (`dycon4/tasks.py:178-199`); `v42.map_merge: freshest` (`dycon42/config/defaults.yaml:23`) | **Ablated.** Test-time knockout on trained v4 (received maps not merged): −0.5 (5 seeds, `ablations/v4/_tables/data/robustness_S5.txt`). Trained v4.2 with a learned merge (`lmerge`): 144.5 vs 150.7, paired −6.2 (p = 0.139, 6 seeds) (`ablations/v4.2/lmerge/data/v42_lmerge_paired.txt`, was `results_v42/v42_lmerge_paired.txt`; the new path follows the ARM rule of `scripts/oneoff/reorganize_20261217.py:76`, because the file was written after the dry run). The v4.2 `noMap` arm (map lifetimes 0) is training (`dycon42/config/v42_noMap.yaml`). **Correction (names of 2026-12-18, Appendix B):** the v4.2 `noMap` arm is **no map sharing** (`v4.share_map: false`, live-tree `dycon42/config/v42_noMap.yaml:1-4`), not lifetimes 0; the lifetimes-0 arm is `noMapMem` (J7). `noMap` finished at 18:59 JST: 138.1 vs 150.7, paired −12.6 (sd 14.0, p = 0.077), Welch p = 0.033 (`ablations/v4.2/noMap/data/v42_noMap_paired.txt`, by rule; was `results_v42/v42_noMap_paired.txt`; Part 6.10). |
| C6 | Gradient through messages | USER CHOICE | v2 / v4: the TD gradient flows through all K rounds into the sender (Research log §7.5); v4.2 / v4.3: messages carry no gradient (`docs/ALGORITHMS.md:852`) | v4.2's claims are discrete (argmax job, certainty), so there is no useful gradient through them; its learned parts are trained by $\mathcal L_{job}$, $\mathcal L_{pred}$, $\mathcal L_{int}$ instead (L5). |
| C7 | Communication metric M7 | RESTRICTION | v4's formula for every DyCon version (`dycon/metrics.py: dycon_comm`, Research log §23.2) | Cost: M7 does not show v4.2's smaller message (67–72 numbers against v4's 86); measured 4573 bytes for v4.2 against 4524 for v4 (Research log §23.2). Message counts per step (15 for 5 agents) are comparable. |
| C8 | Reconnection rule | USER CHOICE | `reconnect.mode: rule` (`dycon/config/dycon.yaml:285`): an agent that heard nothing for more than `tau_iso` = 3 steps is steered home (`:326-328`) | User, 2026-11-17, "although the isolation diagnosis did not confirm the hypothesis" (`:263-267`). It is applied in training and evaluation, in mode A, whenever $K > 0$ (`dycon/rollout.py:85-96`), so to v4, v4.2 and v4.3 (`tr_A_v42` seed 1001 ran with `reconnect.mode: rule`: `ablations/v4.2/_reference/data/tr_A_v42/dycon/seed1001/effective_config.yaml:344-345`, was `results_v42/tr_A_v42/...`). Cost: the baselines have no reconnection, so comparisons must say so (`:267`). Not ablated on v4 or later. |

---

### 2.5 Consensus

The three DyCon versions differ mainly here. v4 averages plan logits; v4.2 fuses discrete claims by maximum and adds a
learned response; v4.3 keeps v4.2's learned round 0 and replaces everything after it by a fixed rule (Part 4).

**v4 (averaged plan copies).**

| # | Element | Class | Value and source | Why, cost, evidence |
|---|---|---|---|---|
| K1 | Consensus step size | TUNABLE | $\varepsilon = 0.5$ (`dycon/config/dycon.yaml:103`, brief) | **Ablated** as "no consensus" ($\varepsilon = 0$ and $\mathcal L_{acc}$ off, `dycon4/config/v4_eps0.yaml:14`, `:19`). Trained, 5 seeds: 128.6 vs 142.5 (+13.9 for consensus, Welch p = 0.113) (`ablations/v4/_tables/data/consensus_vs_comm_S5.txt`, was `results_v4/consensus_vs_comm_S5.txt`). 12 seeds: 130.0 vs 134.1 (−4.1, Welch p = 0.45; Research log §15). Test-time on trained v4: −2.5 (paired p = 0.0026, Research log §22, FINDINGS item 11). |
| K2 | Number of rounds (v4) | TUNABLE | $K = 3$ (`:101`, brief) | **Ablated.** Trained $K = 0$, 5 seeds: 133.0 vs 142.5 (total effect of messages +9.6, Welch p = 0.240) (`ablations/v4/_tables/data/consensus_vs_comm_S5.txt`); on 3 seeds 125.8 vs 148.4 (−22.6, Welch p = 0.030) (`ablations/v4/_tables/data/mem_compare_S5.txt`). Test-time $K = 0$: −6.2 (5 seeds, `robustness_S5.txt`; paired p = 0.0067, Research log §22, item 16). A sweep over $K$ is still open (Research log §21). |
| K3 | Consensus timing | TUNABLE | `v4.replan_every: 1`, `replan_on_events: false` (`dycon4/config/defaults.yaml:27`, `:30`) | **Ablated**, 6 seeds, Welch vs v4 (12 seeds): every 4 steps 133.2 (−0.9, p = 0.905); only on events 131.4 (−2.6, p = 0.694) (`ablations/v4/_tables/data/v4abl_compare_S5.txt`). No significant loss: replanning every step is not needed. |
| K4 | Warm start of the plan | TUNABLE | $\alpha = 0.7$ (`:102`, brief) | Not ablated. |
| K5 | Weight of the local term | TUNABLE | $\varepsilon_{loc} = 0.5$ (`:305`, assumption "same order as eps") | Not ablated. |
| K6 | Row expiry | TUNABLE | $\tau_{exp} = 3$ steps (`:104`, brief) | Not ablated. It is how a leaver disappears from the plan (Research log §7.5). |

**v4.2 (claims fused by maximum, learned response).**

| # | Element | Class | Value and source | Why, cost, evidence |
|---|---|---|---|---|
| K7 | Claim exchange | TUNABLE | `v42.exchange_claims: true` (`dycon42/config/defaults.yaml:22`) | **Ablated** (`noCons`: teammates' claims never enter the fusion, maps still merged). 152.6 vs 150.7, paired +1.9 (sd 11.3, p = 0.698, 6 seeds) (`ablations/v4.2/noCons/data/v42_noCons_paired.txt`, was `results_v42/v42_noCons_paired.txt`). The learned claim exchange adds nothing measurable; this result motivated v4.3 (`docs/ALGORITHMS.md:918-924`). |
| K8 | Fusion score and age discount | TUNABLE | $p\,\gamma^{age}$ with $\gamma$ = `v42.gamma_age` = 0.9 (`dycon42/config/defaults.yaml:15`; `dycon42/belief.py:39-60`) | Not ablated. Ties go to the priority of the agent a claim came through (`dycon42/belief.py:16`), which makes the result depend on the route. |
| K9 | Rounds are fixed (no dynamic stop) | RESTRICTION | `v42.fixed_rounds: true` (`dycon42/config/v42.yaml:13`; the package default is `false`, `dycon42/config/defaults.yaml:12`) | User, 2026-12-14: "exactly 3 rounds per step, as v4 (fuse / respond + fuse / announce)" (`v42.yaml:20`). Cost: every agent sends in every round (15 messages per step for 5 agents, Research log §23.2) and there is no early stop. Dynamic rounds were only run with latent jobs (v4.2 latent, about 3.5 rounds per step, Research log §23.2), so fixed vs dynamic on explicit jobs is unmeasured. |
| K10 | Number of rounds (v4.2) | TUNABLE | $K = 3$ (`dycon42/config/v42.yaml:20`) | Arm `K5` (fuse / respond × 3 / announce, `dycon42/config/v42_K5.yaml`) is queued in the 2026-12-17 campaign; no result yet. **Result (2026-12-23):** 150.4 vs 150.7, paired −0.3 (p = 0.949, 6 seeds): two more rounds change nothing measurable (Part 6.10). |
| K11 | Learned response $\Delta_{self}$ | USER CHOICE | middle round: $\ell_{ii} \leftarrow \pi_{self} + \Delta_{self}(\cdot)$ (`docs/ALGORITHMS.md:876-877`) | The v4.2 design: an agent re-scores its own job after seeing its teammates' claims. Its value is measured by v4.3 against v4.2 (v4.3 removes it): −11.1, p = 0.086, not significant (Part 6.15). |
| K12 | Certainty of a claim | TUNABLE | `v42.certainty: softmax` (`dycon42/config/defaults.yaml:27`) | Arm `flatCert` ($p = 1$ for every claim, `dycon42/config/v42_flatCert.yaml`) **ablated**: −2.6 (p = 0.70), no measurable value (Part 6.15). |
| K13 | Predictions of teammates | TUNABLE | `v42.predict_teammates: true` (`dycon42/config/defaults.yaml:25`) | Arm `noPred` (`dycon42/config/v42_noPred.yaml`) **ablated**: −3.1 (p = 0.60) (Part 6.15). |

**v4.3 (fixed max rule with a proof).**

| # | Element | Class | Value and source | Why, cost, evidence |
|---|---|---|---|---|
| K14 | A fixed, parameter-free rule after round 0 | USER CHOICE | `v43.enabled: true` (`dycon43/config/v43.yaml:38`); $\Delta_{self}$ built then deleted (`dycon43/agent.py:37`) | User, 2026-12-17: "a consensus with a proof". Why: v4.2's rounds are partly learned, so nothing guarantees that agents end a step with the same table, and K7 showed the learned exchange gains nothing measurable. Round 0 (proposals, predictions, certainties) stays learned. |
| K15 | Total order on claims | REQUISITE | key $(-\text{age}, p, \text{priority}, \text{claimant}, \text{job})$ (`dycon43/consensus.py:40-43`) | The theorem needs $\max$ to be associative, commutative and idempotent. That holds because the key contains every field of a claim, so it is injective and the order is total (`dycon43/consensus.py:11-13`). A route-dependent tie-break, as in v4.2 (K8), would break it. |
| K16 | Freshness first | USER CHOICE | first key $-\text{age}$ (user decision 2026-12-18, `dycon43/config/v43.yaml:5-8`) | The theorem holds for any total order; the order only decides which claim the component agrees on (`dycon43/consensus.py:33`). Why freshness: with the earlier key ($p\,\gamma^{age}$ first) a teammate relaying an agent's own one-step-old explored claim ($p = 1$, score 0.9) beat the agent's fresh proposal whenever its $p < 0.9$ (`dycon43/consensus.py:17-22`). |
| K17 | Every agent sends its whole table in every round | REQUISITE | `check_config` refuses `v42.fixed_rounds: false` (`dycon43/agent.py:190-191`); loop over all $K$ rounds (`dycon43/agent.py:96-128`) | Assumption (a) of the theorem (`dycon43/consensus.py:24-25`). A dynamic stop would let an agent stay silent while its neighbours still need its claims. |
| K18 | Component diameter $D \le K$ | REQUISITE | `consensus.K: 3` (`dycon43/config/v43.yaml:25`) | After $D$ rounds every agent of a connected component holds the component's maximum, column by column (`dycon43/consensus.py:24-33`). Agreement is proven only if $D \le K$. Measured per step by `diam_gt_K` (`dycon43/consensus.py:77-98`). See §2.10 for when it can fail. |
| K19 | Fixed undirected graph and no delay during the rounds | REQUISITE | theorem assumptions (b) and (c) (`dycon43/consensus.py:24-26`) | Needed for the induction step: one round must replace $i$'s table by the max over $i$ and the same neighbours, with ages unchanged. The training channel does not guarantee it (C2, §2.10); the counter `cons_disagree` measures how often a component still disagrees. |
| K20 | Number of rounds (v4.3) | USER CHOICE | $K = 3$ (`dycon43/config/v43.yaml:25`) | User, 2026-12-17: "fixed 3 rounds, all fuse". Same budget as v4 and v4.2, so the message count stays comparable. |
| K21 | No age discount in v4.3 | USER CHOICE | freshness first in round 0 and in the rounds (`dycon43/agent.py` `fuse_with`; `dycon43/consensus.py`); $\gamma$ (`v42.gamma_age`) is unused by v4.3 | User 2026-12-18: freshness first everywhere, so a stale claim never beats a fresh one. (Before the fix, $\gamma$ = 0.9 acted in round 0 through v4.2's `fuse_with`.) |
| K22 | v4.2 ablation switches not available | RESTRICTION | refused: `v42.predict_teammates`, `certainty`, `q_reads_ctx`, `v4.gru_reset_every` (`dycon43/agent.py:192-196`) | v4.3 has its own copy of `forward_step` without these switches. Cost: the noPred / flatCert / noCtxQ / noGRU arms cannot be repeated on v4.3 without code. |

---

### 2.6 Map memory and the job layer

| # | Element | Class | Value and source | Why, cost, evidence |
|---|---|---|---|---|
| J1 | Explicit job set (v4, v4.2, v4.3) | REQUISITE | 5 named jobs: harvest red / green / blue, intercept, scout (`dycon4/tasks.py:25-27`; `model.n_roles: 5`, `dycon4/config/v4.yaml:6`; v4.2 refuses anything else, `dycon42/agent.py:435-438`) | **Evidence that it is needed.** Without named jobs the agents head for the same target far more often: pairs of free agents with the same target 0.62 (v5 FL, 12 seeds) and 0.53 (v5 EB, 6 seeds) against 0.18 for v4 (Welch p < 1e-4) (`results/2026-12-10_plan_homogeneity/data/homogeneity_summary.txt`, was `r_evals/plan_homogeneity_20261210/homogeneity_summary.txt`; Research log §16.4). The same consensus with latent jobs (v4.2 latent) scored 132.9 on 3 seeds and failed the homogeneity gate (0.47 > 0.25) (`archive/v5/data/v42_latent_compare_S5.txt`, `archive/v5/data/gate_3seeds.txt`, was `results_v42/…`; Research log §21). The user keeps this problem open on purpose as the evidence (Research log §16.4). |
| J2 | Availability of a job | REQUISITE | harvest $t$: a present resource of colour $t$ in the map or $j$ carries $t$; intercept: invader present in the map, also while carrying; scout: always (`dycon4/tasks.py:218-222`) | A job without a target cannot be decoded. Intercept is allowed while carrying because `mpe84` has no "hands free" condition on a catch (`dycon4/tasks.py:8-9`). |
| J3 | Deterministic decoding of a job into a target | REQUISITE | greedy nearest-pair matching of same-colour harvesters, intercept = invader 1 step ahead, scouts on a ring (`dycon4/tasks.py:275-339`) | v4's complementarity of targets comes from this matching, not from the consensus: v4 and v5 share job labels equally often (0.47–0.53 of pairs), but only v4 matches targets (Research log §16.4). Agents that agree on the plan reach the same assignment with no message about it (`docs/ALGORITHMS.md:618`). |
| J4 | Scout ring radius | TUNABLE | 0.7 sim (`dycon4/config/defaults.yaml:39`) | Not ablated. |
| J5 | Rule-based map (not learned) | USER CHOICE | 8 landmarks × (info, present, x, y, age), fixed update rules (`dycon4/tasks.py:11-12`, `observe` line 116) | v4's design: shared facts (where a resource is, whether it is gone, where the invader will be) are written by rules, so no network has to learn to encode them in a message. The learned merge alternative (C5) was 6.2 points lower (not significant). |
| J6 | Invader prediction constants | REQUISITE | speed 0.05 sim per step, breach radius 0.12 (`dycon4/config/defaults.yaml:36-37`) | The prediction is only correct if these equal the simulator's values (`mpe84` post-step; breach = home 0.08 + invader 0.03 + 0.01, comment at `:37`). |
| J7 | Map lifetimes | TUNABLE | resource 60, invader 30, "absent" fact 10 steps (`dycon4/config/defaults.yaml:32-34`) | **Ablated** on v4 (short map 10 / 15 / 5, `dycon4/config/v4_mapshort.yaml`), 3 seeds, Welch vs v4 (3 seeds): 130.7 (−17.7, p = 0.196); short map + GRU window 5: 135.4 (−13.0, p = 0.406) (`ablations/v4/_tables/data/mem_compare_S5.txt`). v4.2 with lifetimes 0 (`noMap`) is training; `noMem` (no map, no GRU) is planned (`dycon42/config/v42_noMem.yaml`). **Correction (names of 2026-12-18):** v4.2 with lifetimes 0 is `noMapMem` (`dycon42/config/v42_noMapMem.yaml:1`, `:7-9`), chain arm 3 (`scripts/chain_ablations_20261217.sh:22`), planned, not training; the arm that trained is `noMap`, which turns map **sharing** off (C5). **Result (2026-12-27):** `noMapMem` −6.2 (p = 0.32), `noMem` −4.6 (p = 0.44) (Part 6.15). |
| J8 | Seen-empty margin | TUNABLE | `view_margin` 0.02 (`dycon4/config/defaults.yaml:38`) | Not ablated. |
| J9 | One invader slot in the map | RESTRICTION | landmark 7 is the only invader entry; with several invaders it tracks the nearest seen one (`dycon4/tasks.py:77-84`) | Follows from E9. Cost: with 2–3 invaders an agent tracks, predicts and shares only one. The multi-invader map is postponed. v4 still beats A-QMIX on S5_inv2 (+30.0, Welch p = 0.0028) and S5_inv3 (+30.4, p = 0.0028) (Research log §22, FINDINGS items 12–13). |
| J10 | Job exploration | USER CHOICE | `v4.job_explore: true`: with probability ε the own job is drawn uniformly among the available jobs; replayed from a seed in the state (`dycon4/config/defaults.yaml:9-11`; `dycon4/tasks.py:396-410`) | Sampling from the plan row would not explore once the row is saturated (`docs/ALGORITHMS.md:607`). In v4.2 / v4.3 an explored job is claimed with $p = 1$ (`dycon43/agent.py:78-82`), which is what made freshness-first necessary (K16). Not ablated. |
| J11 | The plan reaches the action (v4) | REQUISITE | `v4.plan_to_q: true` (`dycon4/config/defaults.yaml:15`): the Q-head reads $[h; z; \tau]$ (`docs/ALGORITHMS.md:630`) | **Evidence.** Without the path (noplanQ) v4 falls to 114.7 (6 seeds; −19.4, Welch p = 0.08 vs v4 12 seeds); with the plan only in an auxiliary critic trained by $\mathcal L_{job}$ (auxQ) 117.4 (−16.6, p = 0.003) (`ablations/v4/noplanQ/data/noplanq_compare_S5.txt`, `ablations/v4/auxQ/data/auxq_compare_S5.txt`, was `results_v4/…`; Research log §17, §21). The agents must see their targets as input while they learn. |
| J12 | Teammates' claims in the Q-head (v4.2) | TUNABLE | `v42.q_reads_ctx: true` (`dycon42/config/defaults.yaml:29`) | Arm `noCtxQ`, **ablated**: −8.2 (p = 0.27) (Part 6.15). |

---

### 2.7 Networks

| # | Element | Class | Value and source | Why, cost, evidence |
|---|---|---|---|---|
| N1 | Hidden size and heads | USER CHOICE | $H$ = 128, 4 heads (`dycon/config/dycon.yaml:79-80`, brief) | Brief values, shared with the baselines. Not ablated. |
| N2 | Encoder | USER CHOICE | COPA's masked MHA encoder (Research log §4.1) | The same encoder as A-QMIX and COPA, so that "DyCon − A-QMIX" does not measure an encoder difference (Research log §10.2). |
| N3 | Parameter sharing | USER CHOICE | one network for all agents (Research log §7) | Needed in practice for teams of varying size and for joiners; standard in the COPA code base. |
| N4 | Recurrent memory window | TUNABLE | GRU state carried for the whole episode, `v4.gru_reset_every: 0` (`dycon4/config/defaults.yaml:25`) | **Ablated** on v4. Window 5 steps, 3 seeds: 123.4 vs 148.4 (−25.0, Welch p = 0.008) (`ablations/v4/_tables/data/mem_compare_S5.txt`). Reset every 73 / 37 steps, 6 seeds vs v4 (12 seeds): 130.1 (−4.0, p = 0.548) / 128.7 (−5.3, p = 0.452) (`ablations/v4/_tables/data/v4abl_compare_S5.txt`). Memory over a few steps matters; beyond about 40 steps the loss is not significant. v4.2 `noGRU` is planned. |
| N5 | Carried state replayed in training | REQUISITE | the DyCon learner stores the carried state at the window start and re-runs all K rounds (Research log §4.4) | Without it a carried memory and the consensus cannot be trained: the stock COPA learner starts every window from $h = 0$ (Research log §4.4). Measured effect of the learner alone on A-QMIX: −4.6 (Welch p = 0.37), less than the seed noise (Research log §4.4). |
| N6 | Mixer type | TUNABLE | `model.mixer: aqmix` (`dycon/config/dycon.yaml:94`) | Arm `vdn` (plain sum, `dycon42/config/v42_vdn.yaml`), **ablated**: −29.0 (p = 0.0003): the state-conditioned mixer is essential (Part 6.15). |
| N7 | Monotonic mixing | REQUISITE | softmax weights make $\partial Q_{tot}/\partial q_i \ge 0$ (Research log §4.2) | Each agent can then act greedily on its own $Q_i$, which is what decentralised execution needs. The `vdn` arm keeps this property (a sum is monotonic). |
| N8 | Global state in training only (CTDE) | USER CHOICE | the mixer's hypernetworks read the global state and $M^\ast$ (Research log §4.2) | The same paradigm as every baseline. The global state never reaches an acting agent (O3). |
| N9 | Q-head inputs (v4) | USER CHOICE | $[h_i; z_i; \tau_i]$, no message, no $c$ (`dycon4/config/v4.yaml:7`) | Shared information reaches the action only through the plan, so its effect can be isolated (Research log §16.3: knocking $z$ and $\tau$ out of a trained v4 costs −5.2, paired p = 0.04). |
| N10 | Joiner memory | USER CHOICE | `v4.joiner_from_psi: false`: a joiner starts at $h = 0$ (`dycon4/config/defaults.yaml:6`) | User, 2026-11-25: v2's start from the neighbours' summaries is a side channel. Not ablated; untrained anyway, since training has no joins (E7). |

---

### 2.8 Losses

| # | Element | Class | Value and source | Why, cost, evidence |
|---|---|---|---|---|
| L1 | TD target | USER CHOICE | one step, $\gamma = 0.99$, no double-Q, no terminal mask (`dycon/config/dycon.yaml:176`; Research log §4.3) | Identical to the COPA learner, so all methods share it. |
| L2 | Value-guided job loss (v4) | TUNABLE | $\lambda_{job}$ = 0.1, $\beta$ = 1.0 (`dycon4/config/defaults.yaml:12`, `:14`) | Added because TD alone never rewards choosing a better job: the first v4 campaign collapsed to "scout" for everyone (`docs/ALGORITHMS.md:642`). The weight is flagged "not calibrated" (`:12-13`). Not ablated on v4 (auxQ tests it only without the plan path, J11). |
| L3 | v2 plan losses kept in v4 | TUNABLE | $\lambda_a$ = 0.01, $\lambda_m$ = 0.001, $\lambda_c$ = 0.01 (`dycon/config/dycon.yaml:116-118`, brief start values) | $\mathcal L_{acc}$ was switched off only together with $\varepsilon$ (K1). $\mathcal L_{MI}$ and $\mathcal L_{coh}$ not ablated on v4. A 12-combination grid is defined (`:157-161`); no result file for it was found. |
| L4 | Team role balance in v4 | USER CHOICE | off (`dycon4/config/v4.yaml:12`) | "Job types have a meaning; no pressure to spread them uniformly." |
| L5 | v4.2 losses | TUNABLE | $\lambda_{job}$ = $\lambda_{pred}$ = $\lambda_{int}$ = 0.1 (`dycon42/config/defaults.yaml:17-19`) | Nine coefficient arms ($\lambda \in \{0, 0.2, 0.3\}$, the others at 0.1; `dycon42/config/arms/`) were trained in the 2026-12-17 campaign (**results 2026-12-23**, Part 6.13): the largest losses are λ_int = 0 (−15.0, p = 0.034) and λ_int = 0.3 (−14.7, p = 0.048); none is significant after correcting for the nine tests. v4's plan losses are off in v4.2 (`dycon42/config/v42.yaml:24-30`). |
| L6 | Value-target temperature (v4.2) | TUNABLE | $\beta$ = 1.0 (`dycon42/config/defaults.yaml:16`) | Not ablated. |
| L7 | Intent horizon | RESTRICTION | `int_delay` 8 → label at window start + 8 + 4 = 12 steps (`dycon42/config/defaults.yaml:20`) | Windows are pushed late to label them, and the delay must be a multiple of the window length − 1 = 4 (`dycon42/agent.py:445-446`). So the horizon can only be 4, 8, 12, 16, … steps. |
| L8 | Reach radius of the intent label | TUNABLE | `r_reach` 0.1 sim (`dycon42/config/defaults.yaml:21`) | Not ablated. |
| L9 | $\mathcal L_{job}$ in v4.3 | USER CHOICE | on the round-0 proposal only (`dycon43/agent.py:90`) | A consequence of removing $\Delta_{self}$ (K14): the stored final logits are the round-0 proposal, so v4.2's average of two cross-entropies reduces to one. |
| L10 | Diagnostic colour head | USER CHOICE | $\lambda_t$ = 0.01 (`dycon/config/dycon.yaml:125-126`) | User request, not in the brief. Its gradient never reaches the policy, the plan or the mixer; it only reads what agents go for. |

---

### 2.9 Training protocol, compute and evaluation

| # | Element | Class | Value and source | Why, cost, evidence |
|---|---|---|---|---|
| T1 | Training length | USER CHOICE | 7.5M steps (`dycon/config/dycon.yaml:167`; brief 5M) | User, 2026-11-21. Cost and evidence: v4.2's best checkpoints come at 7.0–7.5M (Research log §23.6), so longer training may still help. |
| T2 | Exploration schedule | USER CHOICE | ε-greedy 1.0 → 0.05, exponential over the run (`:169-170`, brief) | Brief value; shared by every method. |
| T3 | Frozen schedules | TUNABLE | `freeze_schedules_at: null` (`:180`) | **Ablated** on v4 (frozen at 5M), 3 seeds: 128.9 vs 148.4 (−19.5, Welch p = 0.108) (`ablations/v4/_tables/data/mem_compare_S5.txt`). In mode B the frozen run was higher: 120.4 vs 113.1 (+7.2, p = 0.048) (same file). |
| T4 | Optimiser and learner settings | USER CHOICE | RMSprop lr 3e-4, α 0.99, ε 1e-5, batch 256, buffer 1e5 windows, gradient clip 10, target every 200 updates, 8 environments (`:168-178`, brief); one update per 100 steps (`:197`, COPA) | Brief and COPA values, identical for every method so that only the method differs. |
| T5 | Replay window | USER CHOICE | 5 steps ($T$ = 4, `loss.mi_window`, `:119`, brief) | Brief value. It fixes the intent horizon step (L7). |
| T6 | Two learners | USER CHOICE | stock COPA `QLearner` for the stock baselines, the DyCon learner for every DyCon version and the fair A-QMIX baselines (Research log §4.4) | "Standard A-QMIX in the standard A-QMIX trainer" (user). Effect of the learner on A-QMIX: −4.6, Welch p = 0.37 (Research log §4.4). |
| T7 | Fast math | USER CHOICE | TF32 and a CUDA-graph rollout (`:279-282`) | Speed. Cost: statistically equivalent but not bit-identical; the DyCon learner is not bitwise deterministic on the GPU (Research log §15). |
| T8 | float16 replay (v4.2, v4.3) | RESTRICTION | every float array except the reward stored as float16 (`dycon42/install.py:35-47`) | Host RAM: 19.5 KB per window against 36 KB for v4 (Research log §23.1). Cost: about 3 significant digits on positions, ages and hidden states (`dycon42/install.py:40`). |
| T9 | Parallel trainings | RESTRICTION | 3 at once (`scripts/chain_arm.sh:21`), host RAM guard 55 GiB (`scripts/host_ram_guard.sh:14`); v2 default 5 (`dycon/config/dycon.yaml:353`) | One v4.2 training uses about 11.3 GB of host RAM with a full buffer (Research log §23.1); 6 DyCon runs at once caused an OOM kill (`:353`, Research log §13). Cost: about 10.5 h per 6-seed arm, so the 15-arm campaign of 2026-12-17 runs about one week (`r_evals/campaign_20261217/week_2026-12-18.md`, not in the dry run). |
| T10 | Seeds per arm | RESTRICTION | 6 seeds for v4.2 arms (1001–1011), 12 for the headline runs, 3–5 for early v4 arms | Compute (T9). Cost: with 6 against 12 seeds only gaps of about 17 points are detectable at 80 % power (Research log §16.2); many arm effects of 5–15 points remain "not significant" without being shown equal. |
| V1 | Checkpoint selection | USER CHOICE | best mean reward on `val35` (200 episodes, training distribution), every 100k steps (`:179`, `:210`, `:343`) | Selection never uses a test set (`:5-8`). |
| V2 | Reported set and policy | USER CHOICE | S5, 1000 stored episodes per seed, greedy (ε = 0) (`:211`, `:344`) | Stored once with SHA-256 hashes and shared by every method (Research log §2.5). |
| V3 | Statistical tests | USER CHOICE | Welch on seed means when seed sets differ; paired t-test on the same seeds; decision "WORSE only if negative and p < 0.05" (`dycon4/compare.py:62-71`, `dycon4/final_report.py:105-129`, the `*_paired.txt` files) | No correction for multiple comparisons (Research log §22, FINDINGS header): 0.01 < p < 0.05 is suggestive only. |
| V4 | Outlier rule | USER CHOICE | the $k$ seeds farthest from the median are removed in a second table: 2 of 12, 1 of 6 (`dycon4/outliers.py:1`, `:28-29`; user 2026-12-02) | Fixed before training. Every table also shows all seeds; the all-seed table is the main result (Research log §15). |
| V5 | Confidence intervals | USER CHOICE | bootstrap, 10 000 resamples, seed 0 (`:345-346`) | Reproducible per-seed CIs. |

---

### 2.10 v4.3's requisites in detail: when does the theorem apply?

v4.3's claim is not a reward but a guarantee: after the rounds, every agent of a connected component holds the same
claim table (`dycon43/consensus.py:24-33`). The guarantee rests on four REQUISITES (K15, K17, K18, K19). Two of them are
built into the code and always hold; two depend on the environment.

**Always met (by construction).**
- *Total order* (K15): the key contains every field of a claim, so it is injective (`dycon43/consensus.py:11-13`).
- *Every agent sends its whole table in every round* (K17): enforced by `check_config` (`dycon43/agent.py:190-191`).
  Exception, not enforced: `v42.exchange_claims: false` (the noCons switch) is still honoured by v4.3 and zeroes every
  received claim (`dycon43/agent.py:110-111`); `check_config` does not refuse it (`:186-196`). With that switch the
  rounds fuse nothing and agreement fails even with $D \le 3$. So this requisite holds only with
  `v42.exchange_claims: true` (the default; v4.3's config does not change it), and "always hold" above means "always,
  unless that switch is set".

**Diameter $D \le K = 3$ (K18).** A connected graph with $n$ vertices has diameter at most $n - 1$. Therefore:
- every component of at most 4 agents satisfies $D \le 3$, whatever the positions. With training teams of 3 and 4
  (E7) and in S3 / S4, the diameter condition always holds;
- only a component of 5 agents (training teams of 5, S5, D3to5, D5to3) or 6 agents (Dvar) can have $D > 3$, and only
  when the agents stand in a chain-like formation with $r_c$ = 0.8 sim between neighbours (C1);
- how often this happens is not known yet: the counter `diam_gt_K` (`dycon43/consensus.py:77-98`) is logged in
  training (`dycon43/install.py:126-138`). v4.3 was trained on 2026-12-27 (Part 6.15); the counter is not in this report yet.

**Fixed undirected graph and no delay (K19).** The training channel (C2) violates both in some steps:
- *Loss* drops each directed message of each round independently with probability $p \sim U(0, 0.3)$ (Research log
  §2.6). The graph of round $k$ can then differ from that of round $k+1$, and a link can work in one direction only.
  The theorem then does not apply to that step.
- *Delay*: with $d \ge 1$, the message an agent receives in round $k$ is its neighbour's round-$k$ table from $d$ steps
  earlier, with every age increased by $d$ (`dycon43/agent.py:100-112`). Under freshness first (K16) these older claims
  lose to any claim made this step about the same agent, so the step's rounds no longer compose as in the induction.
  The delay is drawn per episode uniformly from $\{0, 1, 2\}$ (`dycon/env/scenario.py:267`), so in expectation two
  episodes in three have $d \ge 1$.
- The counter `cons_disagree` (two alive agents of one component with different (job, claimant) tables,
  `dycon43/consensus.py:77-98`) measures how often agreement still fails. It is computed on the round-0 graph made
  undirected, so it counts disagreement wherever it comes from (diameter, loss or delay).

**What this means for reading v4.3's results.** The theorem is exact in loss-free, delay-free steps with $D \le 3$, and
an upper bound on what the rule can give elsewhere. Whether v4.3 agrees in practice, and whether agreement pays in
reward, are empirical questions for Part 5 and Part 6; neither has a result file yet.

---

### 2.11 Historical elements (v2 and earlier), for reference

These elements are not part of v4, v4.2 or v4.3, but they explain why v4 looks as it does. The v2 ablation ran 3
seeds per arm on S5 (`archive/pre-v4/data/ablation_study.log`, was `results/ablation_study.log`; `docs/V2_STATUS.md:19-23`).

| # | Element | Class | Value and source | Result and why it was dropped or kept |
|---|---|---|---|---|
| H1 | Latent roles | USER CHOICE (brief) | $m$ = 3 (`dycon/config/dycon.yaml:78`) | In the "new" training the plan rows stayed uniform (role entropy ≈ ln 3) in every seed: the consensus ran but carried no information (Research log §10.4). Replaced by v4's 5 named jobs (J1). |
| H2 | Learned observation summary | TUNABLE | $d_\psi$ = 8 (`:306`) | Replaced by v4's explicit map (C3). |
| H3 | ψ read by the Q-head | TUNABLE | `q_read_psi: true` in v2 (`:83`), `false` in v4 (`dycon4/config/v4.yaml:7`) | Without it (`tr_A_abl_noread`) 111.3 ± 2.3 against 126.9 ± 4.3 for `tr_A2` (3 seeds each, `archive/pre-v4/data/ablation_study.log`; `docs/V2_STATUS.md:20`, `:23`). v4 removes the side channel so that information reaches the action only through the plan (N9). |
| H4 | Plan losses $\mathcal L_{div}$, $\mathcal L_{cap}$ | TUNABLE | off since v2 (`dycon/config/dycon.yaml:140`, `:146`) | Without them (`tr_A_abl_noplan`) 129.0 ± 13.2, the best arm, and the only one whose plans carried roles (`docs/CHANGELOG.md:253-256`). |
| H5 | Messages in v1.5 | TUNABLE | $K$ = 3 | Trained with $K = 0$ (`tr_A_abl_K0`): 116.5 ± 3.4 against 126.9 (`docs/V2_STATUS.md:22`). |
| H6 | Invader report in ψ | TUNABLE | `invader_psi: false` (`dycon/config/dycon.yaml:88`) | One seed of three learned a defending strategy (Research log §12.3); in v4 the invader is part of the shared map (`dycon4/config/v4.yaml:8`). |

---

### 2.12 Reading the taxonomy

**What is decided, what is measured.** Most of the environment, the network sizes and the learner settings are USER
CHOICES taken from the brief or from COPA. They are held fixed so that every method sees the same task and the same
optimiser; the results are conditional on them, and none of them was tuned on data. The method's REQUISITES are few
and each has evidence: decentralised inputs (O3), a common frame for the map (O2), the explicit job set and its
deterministic decoding (J1–J3), the plan as an input to the action (J11), a learner that replays the carried state
(N5), monotonic mixing (N7), and, for v4.3 only, the four conditions of the theorem (§2.10).

**What the ablations so far say about the TUNABLES.** In order of effect size on S5:
- *Observation radius* (O1) is the largest lever: +20.7 for v4 at 0.2 L on 12 seeds (Welch p < 0.001). At 0.2 L v4.2
  and v4 are equal (paired p = 0.853).
- *Memory* (N4): a 5-step GRU window costs 25 points on 3 seeds (p = 0.008); windows of 37–73 steps cost 4–5, not
  significant.
- *The plan as an input* is a REQUISITE (J11), but the *consensus on the plan* is not established as one: removing the
  averaging costs −4.1 on 12 seeds (p = 0.45, K1), removing v4.2's claim exchange changes nothing (+1.9, p = 0.698, K7),
  and replanning every 4 steps or on events costs nothing significant (K3).
- *Map sharing* by the fixed freshest-wins rule is at least as good as a learned merge (−6.2, p = 0.139, C5).
  Update 20:12 JST: turning the sharing off in training (`noMap`) costs −12.6 (paired p = 0.077, Welch p = 0.033,
  C5), so the shared map may be a REQUISITE of v4.2's level; suggestive, not established (Part 6.10).

**TUNABLES never ablated** (candidates for Part 6 and Part 7): $\alpha$ (K4), $\varepsilon_{loc}$ (K5), $\tau_{exp}$
(K6), $\gamma_{age}$ (K8), the scout radius (J4), the seen-empty margin (J8), $\lambda_{job}$ and $\beta$ in v4 (L2),
$\lambda_a$ / $\lambda_m$ / $\lambda_c$ in v4 (L3), $\beta$ and $r_{reach}$ in v4.2 (L6, L8). Arms already configured
but without a result: v4.2 `K5`, `noMap`, `noMem`, `noGRU`, `noPred`, `flatCert`, `noCtxQ`, `vdn`, the nine coefficient
arms, and v4.3 itself (`archive/scripts/chain_20261217.sh`, `scripts/chain_ablations_20261217.sh`). Update 20:12 JST:
in this list `noMap` reads `noMapMem` (map lifetimes 0, chain arm 3); the campaign's `noMap` (no map sharing) now has
a result (C5, Part 6.10). USER CHOICES that could
also be ablated if wanted: the radio range (C1), the reconnection rule (C8), job exploration (J10), the own
characteristics in the encoder (O4) and the joiner's memory (N10).

**What the RESTRICTIONS cost.** The single-invader map (J9) and the mode-A-only implementation of v4.2 / v4.3 (O5)
limit the generalisation tests. The compute limits (T9, T10) set the statistical resolution: with 6 seeds per arm an
effect below about 17 points cannot be confirmed against a 12-seed reference, so several "not significant" results in
Part 6 are inconclusive rather than negative. The fixed rounds of v4.2 (K9) and the theorem's channel conditions
(§2.10) mean that v4.2 and v4.3 run with the same message budget as v4, which keeps their comparison fair but leaves
open what a dynamic or longer schedule would give.

---

## Part 3. Environment, observations and communication

This part describes the world every method is trained and tested in: the task, how the agents move, how the
reward is paid, what an agent may observe (mode A and mode B), the shared map that DyCon v4, v4.2 and v4.3 carry,
the radio channel, the scenario sets and the evaluation protocol. It is written for a reader who has not seen the
project before. The methods themselves are in Part 4, the results in Part 5 and the ablations in Part 6; numbers are
given here only where they explain a property of the environment.

Conventions:
- Code paths and result-file citations follow the preface ("How to read this report"): code relative to
  `src/marl-copa/` with line numbers of this tree, result files in the new layout with the old path in parentheses.
- Lengths are in simulator units ("sim") unless metres are given. The arena is $[-1, 1]^2$, so its side is
  $L = 2$ sim = 6.5 m and 1 sim = 3.25 m (`dycon/config/dycon.yaml:26`, `:304`).
- The older text this part rewrites is kept verbatim in Appendix A (Research log §2, §3, §9 and §11).

### 3.1 The task in one paragraph

A team of 3 to 5 robots (up to 6 in one dynamic set) shares a square arena with a home base at the centre. Six
resources, two of each colour (red, green, blue), lie in a ring around home. A robot picks a resource up by
touching it, carries it home and delivers it; then it may pick up again. Each robot has its own skill for each
colour, and a pick-up pays ten times that skill, so *who* picks up *which* colour matters. At the same time one
invader appears at the edge of the arena and walks straight to home; touching it first earns +4, letting it reach
home costs −4. The team reward is the sum of these payments over 145 steps. The task is COPA's `mpe84` scenario,
used unchanged (`copa/environment/mpe84.py`); the project adds a wrapper for stored scenarios, team changes and an
event log (`dycon/env/dynamic_env.py`), a radio channel (`dycon/comm.py`) and an onboard sensor model
(`dycon/env/sensing.py`).

**Why it is a coordination problem.** Three tensions have to be solved by the team, not by one agent:
1. **Colour assignment.** Each agent should pick the colour it is best at, but there are only two resources of each
   colour, so two agents with the same best colour compete.
2. **Harvest versus defence.** Every agent that chases the invader stops harvesting. One defender is enough; zero is
   a likely −4, two waste a harvester.
3. **Information.** Each agent sees only a small disc (mode A) or cone (mode B). An invader seen by one agent is
   unknown to the others unless they are told. This is the gap the radio and the consensus are meant to close.

### 3.2 Geometry and entities

```
Distance from the centre (sim units; 1 sim = 3.25 m). Circles are radial; the wall faces (0.9) and the invader
clip (0.99) are squares, so along a diagonal they lie farther out.

0      0.08    0.12        0.4           0.7          0.9    0.95   0.99 .. 1.40
|-------|-------|-----------|-------------|------------|------|------|--------|
centre  home    breach      resource      scout ring   wall   ring   invader spawn
        edge    radius;     ring starts   (v4 jobs)    face   ends   (circle 1.42,
                agents      (respawn                                 clipped to the
                start here  0.4 .. 0.95)                             +-0.99 square)
```

| Entity | Count | Radius (sim) | Behaviour | Code |
|---|---|---|---|---|
| agent | 6 slots, $n_t$ active | 0.04 | moves with 5 discrete actions | `mpe84.py:59` |
| home | 1, at the origin | 0.08 | fixed | `mpe84.py:72` |
| resource | 6 = 2 red, 2 green, 2 blue | 0.05 | after a pick-up it respawns **at once** at a uniform angle and radius in $[0.4, 0.95)$, clipped to $\pm 0.95$, at least 0.1 from every other live resource | `mpe84.py:83`, `:254-263`, `:271-284` |
| invader | 1 (2 or 3 in `S5_inv2/3`) | 0.03 | spawns on the radius-1.42 circle clipped to $\pm 0.99$; walks **0.05 sim per step straight to home**; after a catch or a breach it is absent for $U\{1..10\}$ steps, then respawns | `mpe84.py:93`, `:248-252`, `:285-292`, `:341` |

- **Touch.** Two entities touch when $\lVert p_a - p_b\rVert \le s_a + s_b + 0.01$ (`mpe84.py:311-315`). So an agent
  touches home within 0.13, a resource within 0.10 and the invader within 0.08; the invader breaches when it is
  within 0.12 of the centre.
- **Invader travel time.** It starts at radius 0.99 to 1.40 and is stopped by home at 0.12, so an undisturbed
  invader needs $(r_0 - 0.12)/0.05 \approx 17$ to 26 steps. An episode of 145 steps therefore sees about 5 to 7
  invaders; measured, v4 handles 4.7 caught + 1.5 breaches = 6.2 per S5 episode (`+v4A_std`, 10 seeds,
  `results/2026-12-06_seeds12/data/seeds12_compare_S5.txt`, was `results_v4/seeds12_compare_S5.txt`).
- **Walls.** `mpe84.py:102-107` adds four `Wall` objects at $\pm 1.4$ with width 1 and endpoints $\pm 1$, so their inner
  faces are at $\pm 0.9$. The wall force is a soft penalty (`multiagent/core.py:266-302`, `contact_force` 100). From
  the code (not measured): an agent's centre touches a wall at $|x| = 0.86$, and its strongest push
  ($5 v_i \le 4$) balances the penalty force at about 0.04 more, so agents stay inside roughly $\pm 0.86$ to $\pm 0.90$.
  The invader is a landmark and is not stopped by walls; it becomes reachable only once it is inside this box.
  Resources up to 0.95 stay reachable because the touch distance (0.10) bridges the gap.
- **Agent–agent contact is soft too** (`multiagent/core.py: get_collision_force`, force 100, margin 0.001): agents can
  overlap. Making them non-penetrable is an open request (Research log §21).

### 3.3 Dynamics: who can catch the invader

Action $a \in \{0, \dots, 4\}$ is a unit direction $u_a \in \{0, -e_x, +e_x, -e_y, +e_y\}$ scaled by the agent's
acceleration $5 v_i$, where $v_i$ is its speed characteristic (`multiagent/environment.py:230-234`,
`dycon/env/dynamic_env.py:146-147`). With mass 1, $\Delta t = 0.1$ and damping 0.25 (`multiagent/core.py:136-138`,
`:213-226`):

$$
\mathbf v \leftarrow 0.75\,\mathbf v + 0.5\, v_i\, u_a,\qquad
\mathbf v \leftarrow \mathbf v \cdot \min\!\Big(1, \frac{v_i}{\lVert \mathbf v\rVert}\Big),\qquad
\mathbf p \leftarrow \mathbf p + 0.1\,\mathbf v .
$$

Consequences, derived from these equations:
- **Top speed.** An agent moves at most $0.1\,v_i$ sim per step. From rest it reaches $0.5 v_i$, then $0.875 v_i$,
  then the cap $v_i$: full speed after 3 steps.
- **Slow agents cannot chase.** The invader moves 0.05 per step. Training speeds are 0.3, 0.5 and 0.7, so an agent
  with $v_i = 0.3$ (0.03 per step) can never catch up from behind, one with 0.5 only matches it, and only 0.7 gains.
  A slow agent can only stop the invader by standing on its path. This is why "intercept" needs the agent's speed
  and why v4's job proposal uses $v_i$ as the matching characteristic of intercept and scout (Part 4).
- **The invader path is predictable.** It always heads straight to the origin, so its future position is known from
  one sighting. The shared map exploits this (§3.9).

### 3.4 Reward

`mpe84.Scenario.reward` (`mpe84.py:323-366`) is called once per active agent and step, in slot order, after the
physics step (`multiagent/environment.py:122-136`). For agent $i$:

1. **Breach.** If the invader is alive and touches home: $r^i \mathrel{-}= 4$ and the invader dies. Evaluation
   **continues** (no return): the same agent can still pick up or deliver in that step. Because the invader is now
   dead, later agents are not charged, so a breach costs the team exactly −4.
2. **Catch.** If the invader is alive and touches agent $i$: $+4$, the invader dies, return. Carrying does not
   matter: a loaded agent can catch and keep its load.
3. **Pick-up.** If agent $i$ holds nothing and touches a live resource of colour $k$ (first in landmark order):
   $+10\,c_{i,k}$, it now holds $k$, return. Two agents on one resource: the lower slot gets it.
4. **Delivery.** If agent $i$ holds something and touches home: $+1$, it holds nothing, return.

$$
r_t = \sum_{i} r_t^i,\qquad \text{M1 (episode reward)} = \sum_{t=1}^{145} r_t .
$$

The reward is shared by the team (CTDE methods learn from $r_t$ only). The wrapper re-classifies every call into
an event (`catch`, `breach`, `collect`, `deliver`) by comparing inventory and invader state before and after it
(`dycon/env/dynamic_env.py:239-289`), and every evaluation checks that the event log reproduces the return exactly
(`dycon/metrics.py:54`, `recompute_reward`; `docs/eval_metrics.md`).

**Where the reward comes from.** Because M1 is exactly $10\sum c\cdot(\text{pick-ups}) + \text{deliveries} +
4\,(\text{caught} - \text{breaches})$ per episode and means are linear, the pick-up part can be recovered from the
reported means. S5, 12-seed runs with 2 outliers removed, inputs from
`results/2026-12-16_v42_report/data/17_task_success_plus_runs_all_sets.csv`
(was `r_evals/v42_report_20261216/17_task_success_plus_runs_all_sets.csv`), arithmetic mine:

| Rank | Method | Reward | Collected | Delivered | 4 × (caught − breaches) | Pick-up part | Share of reward | Value per pick-up | Implied mean skill of picked colour |
|---|---|---|---|---|---|---|---|---|---|
| 1 | COPA | 169.4 | 20.2 | 18.2 | 4 × (5.56 − 0.84) = 18.9 | 132.3 | 78 % | 6.54 | 0.65 |
| 2 | DyCon v4.2 | 147.9 | 22.5 | 20.5 | 4 × (5.08 − 1.23) = 15.4 | 112.0 | 76 % | 4.97 | 0.50 |
| 3 | DyCon v4 | 138.3 | 21.0 | 19.1 | 4 × (4.72 − 1.46) = 13.0 | 106.1 | 77 % | 5.05 | 0.50 |
| 4 | A-QMIX | 108.3 | 15.7 | 14.1 | 4 × (3.90 − 2.13) = 7.1 | 87.1 | 80 % | 5.55 | 0.55 |

What this shows:
- **Pick-ups are three quarters or more of the reward** for every method; defence is 7 to 11 % (A-QMIX 7.1 of 108.3 = 6.6 %, COPA 18.9 of 169.4 = 11.2 %), deliveries the rest.
- **A defence is a swing of 8** (+4 instead of −4), worth about 1.5 average pick-ups.
- **Colour choice is where COPA wins.** Test skills are $U[0.1, 0.9]$, so a colour chosen at random has mean skill
  0.5. v4 and v4.2 pick at exactly that level: their lead over A-QMIX comes from collecting *more* (22.5 against
  15.7), not from collecting *better*. COPA's coach sees every robot's skills and every resource and reaches 0.65.
  This agrees with the per-pick-up skill measured directly for older DyCon versions (0.55–0.56 against 0.63–0.65 for
  the global methods, Research log §0 and §10.5).
- **Deliveries are cheap (+1) but gate the pick-up rate**, since an agent must deliver before it can pick up again.

### 3.5 One environment step, in order

```mermaid
flowchart TD
  A["obs_t (positions, masks, links_t, delay)"] --> B["each agent: own map update, K = 3 radio rounds<br/>(messages sent d steps ago, received now if in range)"]
  B --> C["actions a_t (greedy at test; epsilon-greedy in training)"]
  C --> D["physics: forces, damping, speed cap, walls, soft contacts"]
  D --> E["reward per agent in slot order:<br/>breach / catch / pick-up / delivery"]
  E --> F["post_step: picked resources respawn at once,<br/>invader moves 0.05 to home or waits out its respawn timer,<br/>visibility masks recomputed"]
  F --> G["composition events of step t (join / leave)"]
  G --> H["obs_(t+1): channel draws links_(t+1) from the new positions"]
```

Sources: `multiagent/environment.py:104-138` (physics, then rewards, then `post_step`), `mpe84.py:265-309`
(`post_step`), `dycon/env/dynamic_env.py:155-185` (composition events after COPA's `post_step`), `:329-347` and
`:353-399` (`step`, `observe`). Two consequences:
- The invader moves *after* the reward check. An agent that touches the invader's current position catches it before
  it moves; the observation the agents act on next already shows the moved invader.
- A picked resource is back somewhere else in the ring within the same step, so the six resources are always
  present; what changes is *where*. A remembered position becomes wrong the moment someone picks the resource up.

### 3.6 Characteristics, teams and scenario sets

**Characteristics** $c_i = [c_{i,r}, c_{i,g}, c_{i,b}, v_i]$ (`dycon/env/scenario.py:68-84`, values from
`dycon/config/dycon.yaml:37-40`):

| | Colour skills | Speed $v_i$ |
|---|---|---|
| Training and Val | each from $\{0.1, 0.5, 0.9\}$ | from $\{0.3, 0.5, 0.7\}$ |
| Test sets | each $\sim U[0.1, 0.9]$ | $\sim U[0.2, 0.8]$ |

So the test robots are never seen in training: every test set measures generalisation to new robots. Test speeds
reach 0.2 (slower than any training robot) and 0.8.

**Scenarios.** A scenario fixes every random draw of one episode: team size, characteristics, start positions,
resource and invader start positions, the composition events, the seed of the COPA respawn code (`env_seed`), the
mode-B sensor seed, the packet-drop seed, the channel draws ($p$, $d$) and the mode-B draws ($p_d$, $\sigma$,
perception delay) (`dycon/env/scenario.py:1-29`, `:259-271`). Val and test sets are generated once, stored in
`dycon/scenarios/<set>.json` with a SHA-256 in `MANIFEST.json`, verified at every load, and never regenerated
(`scenario.py: save_set`, `load_set`). **Every method, seed and ablation therefore plays exactly the same
episodes**: the comparisons are paired at the episode level by construction. Training episodes are drawn online from
the same sampler (`dycon/env/dynamic_env.py:291-315`).

**The sets** (specs `dycon/config/dycon.yaml:224-240`; the last two columns computed by me from the stored files):

| Set | Size | Team | Events | Characteristics | Mean $p$ / mean $d$ | Events per episode |
|---|---|---|---|---|---|---|
| training (online) | – | fixed, $n \sim U\{3,4,5\}$ | none | train | $U(0,0.3)$ / $U\{0,1,2\}$ | 0 |
| `val35` (checkpoint choice) | 200 | fixed, 3–5 | none | train | 0.153 / 0.99 | 0 |
| `S3`, `S4`, **`S5`** | 1000 each | fixed 3 / 4 / 5 | none | test | S5: 0.149 / 1.01 | 0 |
| `D3to5` | 1000 | starts 3, joins up to 5 | join every $\nu \sim U\{8..12\}$ steps | test | 0.152 / 1.03 | 2.00 |
| `D5to3` | 1000 | starts 5, leaves down to 3 | leave every $\nu$ | test | – | 2.00 |
| `Dvar` | 1000 | starts 4, kept in 2–6 | join or leave 50/50 every $\nu$ | test | 0.145 / 0.96 | 13.94 |
| `D3to5_slow`, `D5to3_slow`, `Dvar_slow` | 1000 each | as above | every $\nu \sim U\{25..40\}$ | test | – | 2.00 / 2.00 / 3.97 |
| `S5_inv2`, `S5_inv3` | 1000 each | the S5 scenarios | none | test | as S5 | 0 |
| `val` (brief's original, unused) | 200 | 2–4 | mixed, half the episodes | train | – | – |

Notes:
- **S5 is the main test set** because 5 agents is the largest training team; it changes the robots, not the team
  size. S3 and S4 test smaller teams with the same robots' distribution.
- **Dynamic sets.** A joiner takes the least recently freed slot, gets new test characteristics and a uniform
  position in $[-0.95, 0.95]^2$; a leaver is chosen uniformly and drops what it carries
  (`scenario.py:203-258`, `dynamic_env.py:160-185`). With $\nu \sim U\{8..12\}$, the first event comes at step 10 on
  average (computed from `D3to5.json`, `D5to3.json`, `Dvar.json`), so in `D3to5` / `D5to3` the team is complete
  after about step 20 and the rest of the episode is a fixed team. The `_slow` sets put the first event at step
  about 33 instead. **Training never contains events** (`env.event_episode_prob: 0.0`, user choice,
  `dycon.yaml:34`).
- **Multi-invader sets.** `S5_inv2` / `S5_inv3` are the 1000 S5 scenarios plus 1 or 2 extra invaders, drawn with
  COPA's own spawn formula from a generator seeded by the scenario's `env_seed` (`dycon/scenarios_multi_invader.py:1-45`).
  All invaders start at step 0 and each has its own respawn timer. The reward generalises COPA's: every invader at
  home costs −4, and an agent catches at most one invader per step (`dycon/env/multi_invader.py:62-101`). They exist
  for evaluation only, in mode A only (`dynamic_env.py:203-205`). The v4 map has one invader slot, which tracks the
  nearest seen invader (`dycon4/tasks.py:77-84`), so no DyCon version can track several invaders at once (Part 7).

### 3.7 Observations: what the environment returns and what an agent may use

`DynamicResourceEnv.observe` (`dycon/env/dynamic_env.py:353-399`) returns one dictionary per step that mixes local
and global information. Who may read each key:

| Key | Shape | Content | Who may use it |
|---|---|---|---|
| `o` | $[N, 14]$ | per agent: velocity (2), **absolute position** (2), held colour one-hot (4: none, r, g, b), last touched one-hot (6) | agents, through their mask (mode A) |
| `e` | $[8, 7]$ | per landmark (home, 6 resources, invader): position (2) + type one-hot (5) | agents, through their mask (mode A) |
| `c` | $[N, 4]$ | characteristics | own row always; others through the mask |
| `m` = $M_i$ | $[N, N+8]$ | local visibility mask | the agent (mode A) |
| `ms` = $M^{\ast}$ | $[N, N+8]$ | "exists / alive" mask | **mixer (training only), COPA's coach, A-QMIX-full** |
| `links`, `delay` | $[K, N, N]$, scalar | which messages arrive in each round | DyCon and the radio baselines (the radio's output, not knowledge) |
| `ob_self`, `ob_tok`, `ob_mask` | | mode-B sensor output | the agent (mode B) |
| `pos`, `G`, `vel`, `hold`, `at`, `lm_alive`, `join`, `leave`, `since_event` | | physical state and readouts | **nobody acting**: channel, metrics and diagnostics only |

**Locality is enforced, not assumed.** The DyCon agents accept only `LOCAL_KEYS` (`dycon/modules/agent.py:46-49`):
mode A `{o, e, m, c, alive, links, delay, rc}`, mode B `{ob_self, ob_tok, ob_mask, c, alive, links, delay, rc}`
(`rc` exists only with the reconnect `obs` option). `dycon/rollout.py:41-46` strips every other key before each
call, and `tests/test_dycon_leak.py` perturbs every global key and checks that actions and plans stay
bit-identical (`docs/agent_perception.md` §1). The global state reaches DyCon only through the A-QMIX mixer, which
is used for the TD loss during training and never at execution (centralised training, decentralised execution).

### 3.8 Mode A: the visibility disc (all methods)

$$
M_i[j] = \mathbb 1\big[i, j\ \text{alive} \wedge \lVert p_i - p_j\rVert \le \rho_o\big]\ (\text{agents}),\qquad
M_i[k] = \mathbb 1\big[k\ \text{alive} \wedge \lVert p_i - p_k\rVert \le \rho_o + s_k\big]\ (\text{landmarks}),
$$

with $\rho_o = 0.1L = 0.2$ sim = 0.65 m (`mpe84.py:212-246`; radius from `dycon.yaml:27` via `dycon/config.py:469`,
written to `world.observable_range` at `dynamic_env.py:211`). A landmark counts as seen when its *edge* is in range.
The frame is global: positions are absolute, home at the origin. The encoder gives invisible tokens exactly zero
attention weight, so nothing outside the disc enters the agent's encoding (`docs/agent_perception.md` §2).

**How little one agent sees.** The disc covers $\pi\,0.2^2 / 2^2 \approx 3.1\,\%$ of the arena, five disjoint
discs at most 16 % (arithmetic from the radius). Two consequences drive much of this project:
- **Invaders are seen late.** For a standing agent the invader enters its disc at distance $0.2 + 0.03 = 0.23$, which
  it covers in $0.23 / 0.05 \approx 4.6$ steps (Research log §3.2). Without a message, an agent learns of an
  invader only a few steps before it can act.
- **Resources are forgotten at once.** In mode A an entity that leaves the disc is gone from the input the next
  step (`docs/agent_perception.md` §5). Only the recurrent state, the v4 map (§3.9) or a teammate's message keep it.

**The radius is the single strongest knob measured.** v4 at radius 0.1 L against 0.2 L, 0.5 L and unlimited
(`--obs-radius`, `dycon.yaml:27`; 3 seeds 1001 / 1005 / 1007, S5, Welch against `tr_A_v4` on the same seeds;
`ablations/v4/_tables/data/obs_compare_S5.txt`, was `results_v4/obs_compare_S5.txt`):

| Rank | Run | Radius | Reward | Caught / breaches | Collected | vs 0.1 L |
|---|---|---|---|---|---|---|
| 1 | `tr_A_v4_obs02` | 0.2 L (1.30 m) | 156.6 ± 1.3 | 6.3 / 0.5 | 22.5 | +8.3 (p = 0.071) |
| 2 | `tr_A_v4` | 0.1 L (0.65 m) | 148.4 ± 4.3 | 5.2 / 1.1 | 22.4 | – |
| 3 | `tr_A_v4_obs05` | 0.5 L (3.25 m) | 144.2 ± 6.9 | 5.8 / 0.7 | 21.1 | −4.2 (p = 0.431) |
| 4 | `tr_A_v4_obsinf` | unlimited | 116.9 ± 19.3 | 4.3 / 1.6 | 18.2 | −31.4 (p = 0.100) |

- **0.2 L is confirmed on 12 seeds:** `+v4A_obs02` 154.8 ± 3.2 against `+v4A_std` 134.1 ± 14.7, +20.7 (Welch
  p < 0.001) (`ablations/v4.2/obs02/data/v42_obs02_compare_S5.txt`, was `results_v42/v42_obs02_compare_S5.txt`, "All
  seeds"). It also makes training consistent (± 3 against ± 15) and almost removes breaches (0.5 per episode).
- **More is not better beyond 0.2 L.** 0.5 L and unlimited are lower, with a large seed spread for unlimited (98.6 to
  137.1). The cause is not established; the radius is applied to every method alike, and the same unlimited view
  with a memory works for A-QMIX-full (`tr_AQF_mem` 177.8 ± 7.3, Research log §15 and `dycon4/README.md`), so a
  property of v4's encoder or plan with many visible tokens is a candidate, untested.
- **At 0.2 L the methods converge.** v4 r0.2 155.7 ± 2.6 (10 seeds), v4.2 r0.2 154.9 ± 2.9 (5), A-QMIX r0.2
  149.4 ± 4.4 (3), COPA r0.2 146.4 ± 11.5 (3); no difference to v4.2 is significant (Welch p ≥ 0.14;
  `results/2026-12-16_v42_report/data/13_obs02_S5.txt`, was `r_evals/v42_report_20261216/13_obs02_S5.txt`, outliers
  removed). v4.2 and v4 are equal there on the same 6 seeds (paired +0.5, p = 0.85;
  `ablations/v4.2/obs02/data/v42_obs02_paired.txt`, was `results_v42/v42_obs02_paired.txt`). **Reading:** the
  messages and the consensus matter when each agent is nearly blind; with a wider view there is less left to share.
  That is why every main result uses the brief's 0.1 L.

### 3.9 The shared map (DyCon v4, v4.2, v4.3)

v4 introduced an explicit, rule-based map that every agent carries and sends; v4.2 and v4.3 reuse it unchanged
(`dycon42/agent.py:199`, `:280` call `dycon4.tasks.observe` / `merge`; v4.3 inherits v4.2's agent,
`dycon43/README.md`). It is what turns a 3 % disc into team-wide knowledge.

**Content.** Agent $i$ keeps one entry per landmark $k = 0..7$ (home, 6 resources, invader):
$M_i[k] = (\text{info}, \text{present}, x, y, \text{age})$ (`dycon4/tasks.py:11-13`). The landmark index comes from
the mask column, so agents know *which* resource they saw. Positions are in sim units in mode A and $p/L$ in mode B
(+ `--ego`, required for v4 in mode B).

**Update, every step, before any message** (`tasks.observe`, `dycon4/tasks.py:116-156`):
1. **Age** grows by one step for every known entry.
2. **Invader prediction.** A remembered present invader is moved 0.05 towards home; within 0.12 of home (COPA's
   breach distance) it is marked absent. This uses the fact (§3.3) that the invader's path is known.
3. **Expiry.** An entry older than its TTL is forgotten: resources 60 steps, invader 30, "absent" facts 10
   (`dycon4/config/defaults.yaml:32-34`; home never expires).
4. **Own sightings** overwrite the entry when they are fresher (mode A: mask and entity position, age 0; mode B: the
   sensor track with its own age).
5. **Seen-empty (mode A only).** A remembered present landmark that lies within $\rho_o - 0.02$ but is not seen is
   marked absent with age 0. This is how "the resource was taken" is learned and spread (`defaults.yaml:38`).
6. **Home** is always known and present.

**Why these TTLs (my reading of the values; they are user design assumptions, not values from the brief, `defaults.yaml:1-2`):**
the longest invader walk is about 26 steps (§3.2), so 30 steps keeps a predicted invader for its whole approach;
a resource stays where it is until someone picks it up, so a long TTL (60) is usually right; an absent fact goes stale
quickly because the resource reappears elsewhere at once (§3.5), so it lives only 10 steps. Shortening all three
(10 / 15 / 5, `tr_A_v4_mapS`) scored 130.7 ± 16.3 against 148.4 ± 4.3 (−17.7, p = 0.196, 3 seeds;
`ablations/v4/_tables/data/mem_compare_S5.txt`, was `results_v4/mem_compare_S5.txt`): lower, not significant.

**What is sent.** The map is part of the explicit summary $\psi_i = [p_i\ (2);\ \text{held colour}\ (4);\ M_i\ \text{with
age}/10\ (40)]$, 46 numbers (`tasks.py:31`, `:166-169`); v4.2 and v4.3 add one per-step priority bit, 47
(`dycon42/agent.py:46`). There is no learned compression: what a teammate receives is exactly what the sender knows.

**Merge after every radio round** (`tasks.merge`, `tasks.py:178-209`; called at `dycon4/agent.py:142-144`):
- For each landmark, the receiver adopts the **freshest** entry among the maps it received directly in that round,
  if it is fresher than its own. Home is never merged.
- A received entry is aged by the message delay $d$, and a present invader is advanced by $d$ steps along its path,
  so a late report still points where the invader is now.
- The next round sends the merged map, so a sighting can travel up to $K = 3$ hops per step.

```
step t, agent A sees the invader at x            A ---- B ---- C        (A and C out of range)
round 1:  B receives A's map  -> B knows x (age 0 + d)
round 2:  C receives B's map  -> C knows x (age 0 + d)
next steps: everyone predicts x -> x - 0.05 x/|x| per step until a new sighting, a breach prediction or the TTL
```

**Mode B differences.** There is no seen-empty rule in mode B (`tasks.py:49`): an agent cannot tell "not seen" from
"outside the cone or missed with probability $1 - p_d$", so a taken resource stays "present" in the map until its TTL
runs out or a fresher report overwrites it. Whether this explains why v4 is weaker than older DyCon versions in mode
B (`tr_Bego3` 122.3 against `tr_Bego_v4` 113.1, p = 0.043, same 3 seeds, `mem_compare_S5.txt`) is not tested.

**How much the merge is worth at test time** (same trained policy, map merging switched off at test, `nomap`; S5
change against the normal evaluation, 5 seeds; `ablations/v4/_tables/data/robustness_S5.txt`, was
`results_v4/robustness_S5.txt`): −0.5 in mode A, −2.1 in mode B. The trained v4 policy hardly relies on received
maps at test time; the training-time role of the map is a separate question (Part 6).

### 3.10 Mode B: the onboard cone (DyCon only)

Mode B replaces the omniscient disc with a model of a forward-looking onboard sensor (`dycon/env/sensing.py`;
details `docs/agent_perception.md` §4–§5). The noise is always on; there is no flag to switch it off
(`dycon.yaml:58-62`).

| | Value | Source |
|---|---|---|
| Field of view | aperture $\varphi = 120°$ | `dycon.yaml:55` |
| Range | $R = \sqrt{2A/\varphi}$ with $A = \pi (0.1L)^2 = 1.327$ m², the area of mode A's disc: 1.126 m = 0.346 sim at 120° | `dycon.yaml:56`, `:350` |
| Heading | direction of the velocity; held while the speed is ≤ 0.05 sim/s; 0 at the start | `sensing.py:157-163`, `dycon.yaml:314` |
| Detection | entity $j$ is detectable iff $\lVert p_j - p_i\rVert \le R + s_j$ and its bearing is within $\pm\varphi/2$; then detected with probability $p_d \sim U(0.7, 1)$ per episode | `dycon.yaml:310` |
| Position noise | $\mathcal N(0, \sigma^2 I)$, $\sigma \sim U(0, 0.05L)$ per episode (up to 0.33 m) | `dycon.yaml:311` |
| Perception delay | detections arrive $d_p \in \{1, 2\}$ steps late (per episode) | `dycon.yaml:57`, `sensing.py:197-201` |
| Tracks | a detection is kept, position frozen, with a growing age, until 5 steps after the last detection | `dycon.yaml:312`, `sensing.py:203-204` |
| Token (10 numbers) | relative position in the own frame (2), type over {agent, home, r, g, b, invader} (6), $q$ (1: an agent carries / 1 for landmarks), age (1) | `sensing.py:7-15` |
| `--ego` | positions converted to the global frame with the agent's **own** pose: $p_j = \hat p_i + R(\hat\theta_i)\,r_{ij}$; own token gains $p_i/L$, $\cos\theta_i$, $\sin\theta_i$, $p_{home}/L$ (18 numbers) | `dycon.yaml:67-72`, `docs/agent_perception.md` §4b |

`--ego` assumes each robot knows its own pose in a frame shared by the team (motion capture or shared localisation);
it never receives another entity's true position. Every mode-B run in this report uses it, and v4 refuses mode B
without it (`dycon4/README.md`). Per-episode averages over the stored S5 set: $p_d = 0.851$, $\sigma = 0.051$ sim,
perception delay 1.49 steps (computed from `dycon/scenarios/S5.json`). Mode B is implemented for DyCon only: COPA's
encoder and the A-QMIX baselines are mode A only, so no baseline exists in mode B (Research log §9.1).

**Why mode B is harder for defence.** With the equal-area cone the invader is usually *sensed* (the cone is longer
than the disc, 0.35 against 0.2 sim, and it sweeps as the agent turns), but it is caught much less often after
being sensed: 55 % against 79 % in mode A for the DyCon of Research log §9.3. The likely cause is the perception
delay: the invader moves 0.05 per step, so a 1–2 step old position is off by 0.05–0.10, about the catch distance
(0.08); frozen track positions and heading flips add to it (Research log §9.3). On 12 seeds, v4 in mode B scores
116.9 ± 3.0 against 134.1 ± 14.7 in mode A (−17.1, Welch p = 0.002; all seeds,
`ablations/v4/_tables/data/v4abl_compare_S5.txt`, was `results_v4/v4abl_compare_S5.txt`), with 2.5 breaches per
episode against 1.5.

**Sensor shape matters more than its area** (v4, mode B + ego, 3 seeds 1001 / 1005 / 1007, Welch against the
standard 120° / 1.126 m cone; `ablations/v4/_tables/data/obs_compare_S5.txt`; cone areas $(\varphi/2)R^2$ computed
by me):

| Rank | Run | Cone | Area | Reward | Caught / breaches | vs standard |
|---|---|---|---|---|---|---|
| 1 | `tr_Bego_v4_c120r325` | 120°, 3.25 m | 11.1 m² | 135.9 ± 6.4 | 4.9 / 1.4 | +22.8 (p = 0.011) |
| 2 | `tr_Bego_v4_c120r2` | 120°, 2.0 m | 4.2 m² | 133.8 ± 3.0 | 4.3 / 1.8 | +20.6 (p = 0.002) |
| 3 | `tr_Bego_v4_c60` | 60°, 1.592 m | 1.327 m² | 115.6 ± 2.0 | 3.2 / 2.6 | +2.4 (p = 0.364) |
| 4 | `tr_Bego_v4_c90` | 90°, 1.300 m | 1.327 m² | 114.3 ± 3.8 | 3.2 / 2.6 | +1.2 (p = 0.704) |
| 5 | `tr_Bego_v4` | 120°, 1.126 m | 1.327 m² | 113.1 ± 3.5 | 3.3 / 2.5 | – |
| 6 | `tr_Bego_v4_c30` | 30°, 2.252 m | 1.327 m² | 111.1 ± 2.3 | 2.9 / 2.7 | −2.0 (p = 0.455) |

At equal area, the aperture does not matter (30° to 120° within ± 2.5, none significant). A longer range at 120°
helps a lot, but it also gives 3 to 8 times the area, so it is a stronger sensor, not a better shape. Even the
largest cone (135.9) stays below mode A at 0.1 L on the same seeds (148.4).

### 3.11 What each method sees and hears when it acts

| Method | Own state | Others in range | Outside range | From teammates | Memory across steps |
|---|---|---|---|---|---|
| A-QMIX | ✓ | ✓ ($M_i$) | ✗ | nothing | GRU, but training restarts it at every replay window (`dycon4/aqmix_comm.py:5-7`) |
| A-QMIX + mem / map / comm (`aq_*`, Part 4) | ✓ | ✓ ($M_i$) | own map (`aq_map`) | v4's radio, no plan: merged maps and one token per heard teammate (`aq_comm`) | carried GRU, map |
| A-QMIX-full | ✓ | ✓ | ✓ ($M^{\ast}$, an oracle) | (sees them directly) | GRU (carried in `tr_AQF_mem`) |
| COPA | ✓ | ✓ ($M_i$) | only through $z_i$ | a strategy $z_i$ from an **omniscient coach** every 4 steps, perfect downlink | GRU |
| DyCon v4 / v4.2 / v4.3, mode A | ✓ | ✓ ($M_i$) | own map | $c_l$, $\psi_l$ (position, load, map), plan rows (v4) or claim tables (v4.2 / v4.3), lossy and delayed, ≤ K hops per step | GRU, map |
| DyCon v4, mode B + ego | ✓ (+ own pose) | cone tracks | own map | as in mode A | GRU, map, tracks |

Sources: Research log §3.4 and §10.1, `dycon4/README.md`, `dycon4/config/defaults.yaml:20-24`, `dycon4/aqmix_comm.py:1-12`, `dycon43/README.md`.
The coach's period and downlink cost are COPA's (`dycon.yaml:201`, `:342`). The point of DyCon is the last two rows:
the team should reach what COPA's coach reaches without anyone holding the global state.

### 3.12 The radio channel (DyCon and the radio baselines)

`dycon/comm.py` simulates the channel inside each environment worker, so every random draw comes from the scenario
and is identical for every method (`comm.py:1-22`).

- **Graph.** $G_t[i,l] = 1 \iff i \ne l$, both active and $\lVert p_i - p_l\rVert \le r_c = 0.4L = 0.8$ sim
  (2.6 m) (`comm.py:49-64`; `dycon.yaml:28`). For scale: two agents on opposite sides of home in the resource ring
  are 0.8 to 1.9 apart, so the team is often split into components, and information crosses the arena only by
  relaying, up to $K = 3$ hops per step.
- **Rounds.** $K = 3$ rounds per step (`dycon.yaml:101`). In each round every agent broadcasts one message; each
  directed message (receiver, sender, round) is kept independently with probability $1 - p$
  (`comm.py:66-79`). A lost message removes that neighbour from that round only.
- **Loss.** $p \sim U(0, 0.3)$ per episode (`dycon.yaml:46`).
- **Delay.** $d \in \{0, 1, 2\}$ steps per episode, the same for every message of the episode (`dycon.yaml:47`).
  The receiver takes round $k$'s message as it was sent $d$ steps earlier (`dycon/modules/consensus.py:132-148`). In
  the first $d$ steps of an episode nothing arrives (the history is empty and counts as "no message").
- **Range at receive time.** A delayed message is received if sender and receiver are in range *now*; the sender must
  have been alive when it sent (`dycon.yaml:324`).
- **Cost (metric M7).** $4K\sum_i (1 + d_c + d_\psi + m\,|S_i|)$ bytes per step, $|S_i|$ = plan rows held
  (`comm.py:82-99`). For v4: $d_c = 4$, $d_\psi = 46$, $m = 5$. v4.2's claim rows are counted with the same
  formula, so M7 does not show v4.2's smaller message (Research log §23.2).
- **Isolation rule.** For the DyCon agents in mode A with $K > 0$, an agent that has heard nothing for more than
  $\tau_{iso} = 3$ steps gets its Q-values blended towards the move to home before action selection
  (`dycon/rollout.py:86-96`, `:121-130`; `dycon/reconnect.py:77`; `dycon.yaml:285`, `:326-328`). The trained
  `+v4A_std` and `tr_A_v42` runs used it (`reconnect: mode: rule` in the `effective_config.yaml` of seed 1001, the
  one I checked). The radio
  baselines refuse it (`dycon4/aqmix_comm.py:184-185`); stock A-QMIX and COPA do not use the DyCon rollout.

**Why the imperfections matter for the methods.** v4.3's consensus has a proof only when the receive graph is fixed
and undirected, there is no delay, everyone sends in every round, and each component has diameter ≤ K
(`dycon43/consensus.py:24-33`). The channel breaks each of these on purpose: independent drops make the receive
graph directed, two episodes in three have a delay, and the component diameter is not bounded. v4.3 therefore logs
how often agents still disagree (`cons_disagree`, `diam_gt_K`; Part 4).

**How sensitive the trained policies are** (same checkpoint, fixed loss probability or no messages at test time;
S5 change against the normal evaluation, 5 seeds each; `ablations/v4/_tables/data/robustness_S5.txt` and
`ablations/A-QMIX/_tables/data/fair_robustness_S5.txt`, was `results_v4/robustness_S5.txt` and
`results_v4/fair_robustness_S5.txt`):

Sorted by the no-message change, least damage first:

| Rank | Policy | $p = 0.3$ | $p = 0.6$ | $p = 0.9$ | no messages (K = 0) |
|---|---|---|---|---|---|
| 1 | v4, mode B (`tr_Bego_v4`) | −0.3 | +0.0 | −0.4 | −5.5 |
| 2 | v4, mode A (`tr_A_v4`) | −0.0 | −0.7 | −2.7 | −6.2 |
| 3 | A-QMIX + map + radio (`tr_AQ_comm`) | −0.4 | −0.5 | −6.9 | −19.0 |
| 4 | v2 DyCon without plan losses (`tr_A_abl_noplan`) | −0.2 | +0.2 | −4.3 | −36.0 |

- v4 tolerates even 90 % loss (−2.7) and loses only 6.2 without any message. A plausible reason, not tested: the map
  is carried across steps and merged freshest-wins, so one message that gets through refreshes it, and the
  prediction fills the gaps.
- The A-QMIX radio baseline, which reads teammates directly, depends on the radio three times as much (−19.0), and
  the older DyCon without map collapses without messages (−36.0).
- This bounds what the consensus can add at test time on S5. Whether the messages matter more during training is a
  separate question (Part 6).

### 3.13 Episodes

- Every episode lasts **145 steps** and never ends early (`mpe84.py:375-377`; `dycon.yaml:29`).
- Agents start evenly spaced on a circle of radius 0.12 around home (`dycon.yaml:204`; `scenario.py:87-90`), at rest,
  carrying nothing.
- At reset, numpy's global RNG is seeded with the scenario's `env_seed`, so the inherited COPA respawn code
  (resource positions, invader positions and delays) is reproducible scenario by scenario
  (`dynamic_env.py:91-95`).
- Invaders still on their way at step 145 are neither caught nor breached and are not reported (user decision,
  `docs/eval_metrics.md`).

### 3.14 Evaluation protocol

**Training and checkpoint choice.** Every run trains for 7.5 M environment steps with 8 parallel environments
(`dycon.yaml:167-168`). Every 100 k steps a checkpoint is saved and evaluated in a background process on **Val =
`val35`** (200 stored episodes, training characteristics, teams 3–5), greedily ($\varepsilon = 0$, role temperature at
its final value; `dycon/val_worker.py:7-14`, `dycon/evaluate.py:311`). The checkpoint with the highest mean Val reward is copied to
`best_val/` (`dycon/train.py:293-298`). **Test sets never choose a checkpoint** (`docs/eval_metrics.md`, "Checkpoint
choice"). A periodic evaluation on the first 200 S5 episodes (`--eval-every`) exists for monitoring only and never
selects (`dycon.yaml:351-352`).

**Test.** The `best_val` checkpoint of every seed plays **all 1000 stored episodes** of a test set once, greedily
(`dycon/evaluate.py:87`, `:311`; `dycon.yaml:344`). Metrics per episode (`dycon/eval_metrics.py`,
`docs/eval_metrics.md`): reward M1; invaders caught and breaches; defence success rate caught / (caught + breaches)
(per episode, and pooled); resources collected; deliveries; the split of failed defences into unseen / seen but not
chased / seen and chased (`eval_metrics.py:69`). Per seed: mean, std, standard error, median, min, max and a 95 %
bootstrap CI (10 000 resamples, seed 0; `dycon/final_eval.py:236`).

**Val and S5 rank differently.** Val has smaller teams (3–5) and the discrete training skills, so its rewards are
lower, and the ranking of variants can change between Val and S5 (Research log §11 gives an example). Only test-set
numbers are reported.

**Over seeds.** The unit of every comparison is the **seed**: mean ± std (ddof 1) over the per-seed means. With 1000
episodes the per-seed standard error is about 1 reward point, while seed-to-seed std is 3 to 15 (e.g. ± 2.6 to
± 12.0 in `seeds12_compare_S5.txt`, which holds only trimmed tables, and ± 14.7 for v4's 12 seeds untrimmed in
`results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt`, was `results_v42/v42_12_compare_S5.txt`). **The number of seeds, not the number of episodes, limits every conclusion.**
Seeds are 1001, 1003, … (odd): 1001–1011 for 6-seed arms, 1001–1023 for the 12-seed `+` runs. The DyCon learner is
not bitwise deterministic on the GPU, so a re-run of a seed is not an exact copy (Research log §15).

**Tests.**
- **Welch's t-test** (unequal variances) on the per-seed means, against a reference run: `scipy.stats.ttest_ind(...,
  equal_var=False)` (`dycon4/compare.py:62-71`). Used for every tier list (`dycon4.compare`, `dycon4.eval_groups`).
- **Paired t-test** on the seeds both runs have, all seeds kept: `scipy.stats.ttest_rel` (`dycon42/paired.py:27-35`).
  It would remove a seed effect shared by two runs (same seed, same episodes). Measured on 2026-12-27, there is almost none: the
  median correlation between two runs over the seeds is 0.02. So the paired test is no stronger than Welch's here, and both
  are given. It was the main test for the v4.2 and v4.3
  arms. Decision rule used to rename v4.2: `WORSE` only if the mean difference is negative and p < 0.05, otherwise
  `NOT_WORSE` (`paired.py:60`).
- All p-values are two-sided; no correction for multiple comparisons is applied (none in the code).

**Outlier rule** (user, 2026-12-02, fixed before the 12-seed campaign; `dycon4/outliers.py:1-34`): per run, take the
median S5 reward over all its seeds and remove the $k$ seeds farthest from it (ties: the lower seed); $k = 2$ for
12-seed runs, $k = 1$ for 6-seed arms. The removed seeds are listed with their reason in
`dycon4/config/excluded_seeds.yaml`; their data stay on disk. Every main table is given twice, with and without
removal, because the rule can move a verdict: for example v4 against its no-consensus arm is −4.1 (p = 0.45) on all
12 seeds but −12.1 (p = 0.017) after removal, since removal took v4's two worst and the other arm's two best seeds
(Research log §15). Paired tests keep all seeds.

**Run names.** `+…` runs have 12 seeds (e.g. `+v4A_std`, `+v42A`, `+COPA_std`), `tr_…` runs 3 to 6; `A` / `Bego` in a
name is the observation mode (B with `--ego`).

**What has and has not been evaluated.** S5 for every run; S3, S4, `S5_inv2` and `S5_inv3` for the main `+` runs
(`results/2026-12-16_v42_report/data/17_task_success_plus_runs_all_sets.md`, was
`r_evals/v42_report_20261216/17_task_success_plus_runs_all_sets.md`). On these four sets the order is the same as on
S5 (outliers removed, reward):

| Set | Rank 1: COPA | Rank 2: v4.2 | Rank 3: v4 | Rank 4: A-QMIX | v4 vs v4.2 (Welch p) |
|---|---|---|---|---|---|
| S5_inv3 | 187.6 ± 13.8 | 162.1 ± 7.9 | 150.7 ± 13.4 | 118.5 ± 6.8 | −11.3 (0.036) |
| S5_inv2 | 179.3 ± 12.4 | 156.0 ± 7.7 | 145.2 ± 13.1 | 113.6 ± 6.6 | −10.8 (0.041) |
| S5 | 169.4 ± 10.7 | 147.9 ± 7.5 | 138.3 ± 12.0 | 108.3 ± 7.0 | −9.6 (0.049) |
| S4 | 139.4 ± 9.9 | 121.2 ± 6.5 | 112.5 ± 10.6 | 86.8 ± 5.3 | −8.7 (0.043) |
| S3 | 106.7 ± 8.2 | 90.5 ± 6.2 | 83.4 ± 8.9 | 63.7 ± 4.7 | −7.0 (0.057) |

Rewards grow with more invaders because each extra invader is an extra chance of +4 for a team that defends well.
**The dynamic sets (D3to5, D5to3, Dvar and their `_slow` variants) have not been evaluated on any current model**: I
found no `evals/D*` file under `results_v4/` or `results_v42/` in the live tree. Since training never contains
joins or leaves (§3.6), robustness to team changes is untested (Part 7).

---

## Part 4. Methods

This part describes every method of the project, one subsection each, in the order A-QMIX (4.2), COPA (4.3), DyCon v4
(4.4), v4.2 (4.5), v4.3 (4.6), v5 (4.7), the failed field and price designs Mag1-3 and Umbra (4.8), and a side-by-side
summary (4.9). Section 4.1 holds what all of them share, so the later sections only describe what differs.

Every subsection answers the same six questions:
1. **What it does**, in one paragraph, and why it was built.
2. **Inputs**: what an agent may use when it acts (execution), and what only the training sees.
3. **Where the learning is**: every learned module and the loss that trains it.
4. **What is fixed**: every rule that is hand-coded and has no parameters.
5. **Consensus**: how agents come to agree, if they do.
6. **Cost**: parameters, bytes on the radio, training time and memory.

Conventions. $i$ is the acting agent, $j$ a column of a plan or claim table (the agent the entry is *about*), $l$ a
sender. Code locations and result files are cited as the preface ("How to read this report") explains. The full formulas of the
shared blocks are in Research log §4 and `docs/ALGORITHMS.md` §1-2; this part explains them and does not repeat every
shape. The environment, the map and the radio are in Part 3 (§3.9 map, §3.12 radio).

---

### 4.1 What every method shares

**Centralised training, decentralised execution (CTDE).** Every method trains one agent network whose parameters are
shared by all agents, plus a mixer that sees the global state during training only. When acting, an agent uses only
its own observation and, for DyCon, the messages it received (`dycon/modules/agent.py: LOCAL_KEYS`; the v4.2 and v4.3
agents raise an error on any other input, `dycon42/agent.py:183-185`, `dycon43/agent.py:43-45`).

**The local encoder** (COPA's masked multi-head attention, `copa/modules/attention.py: MHA`; Research log §4.1). Each
agent builds tokens for the agents and landmarks and attends only over the tokens its visibility mask $M_i$ marks as
visible (radius $\rho_o$ = 0.1 L). Masking then renormalising is a softmax over the visible tokens, so an invisible
entity has exactly zero weight: the encoder output $e_i \in \mathbb R^{128}$ depends only on what $i$ sees. This is
why partial observability is real in every method, and why the A-QMIX-full oracle (§4.2) differs from A-QMIX only in
the mask. The encoder has 250 240 parameters in every agent network (`docs/ALGORITHMS.md` §3, §7.2).

**The monotonic mixer** (A-QMIX mixer, `copa/modules/mixer.py: Mixer.forward`; Research log §4.2). Four
hypernetworks read the global state with the global mask $M^\ast$ and output the mixing weights; a softmax keeps them
non-negative, so $\partial Q_{tot}/\partial q_i \ge 0$. **Why it matters:** monotonicity makes the team's greedy joint
action the tuple of each agent's greedy action, so every agent can act on its own $Q_i$ at execution. The weights are
averaged over active agents, so the mixer works for any team size. 998 400 parameters; COPA replaces the
hypernetworks by MLPs of its coach features (§4.3).

**TD learning** (Research log §4.3-§4.4). One-step target from target networks refreshed every 200 updates, replay of
$10^5$ windows of 5 steps, RMSprop with lr $3\cdot10^{-4}$, gradient norm clipped at 10, ε-greedy from 1.0 to 0.05,
8 environments, 7.5 M steps. Two learners exist:
- **COPA's stock `QLearner`** (`copa/modules/q_learner.py`) trains the stock baselines A-QMIX, A-QMIX-full and COPA.
  It starts every replay window from a zero hidden state.
- **The DyCon learner** (`dycon/learner.py`) trains every DyCon version and the fair A-QMIX baselines. It stores the
  carried state (GRU, map, plan or claim tables) at each window start and **re-runs every consensus round of every step
  of the window**, including delayed messages (the two previous steps are stored). **Why:** a carried memory and a
  consensus that spans steps can only be trained if the replay reproduces them.

The learner choice changes A-QMIX's result by less than the seed noise: the same A-QMIX network in the DyCon learner
scored 109.1 ± 5.1 (5 seeds) against 113.8 ± 14.0 for stock A-QMIX (10 seeds), −4.6, p = 0.37 (Research log §4.4).

---

### 4.2 A-QMIX and its variants (baselines)

**What it does.** A-QMIX is COPA's attention version of QMIX with no communication and no coordination signal: each
agent encodes its own view, passes it through a GRU and outputs five Q-values; the mixer combines the chosen values in
training. It is the "no communication" reference: anything DyCon gains over it must come from memory, shared
information or coordination.

**Inputs.**
- Execution: its own tokens $[o_l;\ c_l - 0.5;\ \mathrm{onehot}(a^{prev}_l)]$ for the visible agents, landmark tokens
  $e_k$, the mask $M_i$ (`docs/ALGORITHMS.md` §3). No messages.
- Training only: the global state for the mixer.

**Where the learning is.** Encoder (250 240), GRU (99 072), Q-head MLP 128→128→5 (17 157), mixer (998 400), all
trained by $\mathcal L_{TD}$ only (`docs/ALGORITHMS.md` §3).

**What is fixed.** Nothing beyond the architecture. Two upstream details matter for the comparison:
- `Agent.q()` returns the attention feature $e_{i,t}$, not the GRU output, as the next hidden state, so the GRU sees
  $e_{i,t-1}$: **one step of memory**, and each training window starts from zero (Research log §5). DyCon carries its
  real GRU state, so a DyCon-A-QMIX gap mixes memory with coordination; the fair baselines below separate them.
- A layer `fc1` (Linear 128→128, 16 512 parameters) is computed but never used (`docs/ALGORITHMS.md` §3).

**Consensus.** None.

**Variants.**
- **A-QMIX-full** replaces $M_i$ by $M^\ast$ in the encoder, when acting and in the stored windows: every agent sees
  every entity. It is an **observability oracle** ("the same network with perfect information"), not a deployable
  method (`docs/ALGORITHMS.md` §4).
- **Fair A-QMIX baselines** (`dycon4/aqmix_comm.py: AQAgent`, lines 42-176; `docs/ALGORITHMS.md` §9). Trained in the
  DyCon learner with $\mathcal L = \mathcal L_{TD}$ only. They add, as extra attention tokens and with no plan or
  consensus: a carried GRU (`tr_AQ_gru`), the agent's own v4 map as 8 tokens (`tr_AQ_mem`), and v4's radio: the merged
  maps plus one token per heard teammate with its position, held colour and characteristics (`tr_AQ_comm`; 12 seeds as
  `+AQMIX_memComm`). **Why:** `+AQMIX_memComm` has the same memory and almost the same information as DyCon v4 (it also gets its own skills); only the plan,
  the consensus and the target decoding are missing. It is the control that tells whether the coordination layer adds
  anything beyond the information it carries (Part 5, Part 6).

**Cost.** Agent 383 006 parameters, mixer 998 400, 0 bytes on the radio (`docs/ALGORITHMS.md` §8). The fair `aq_comm`
baseline sends $4\cdot K\cdot\sum_i(1+4+46)$ = 3060 bytes per step for 5 agents (`docs/ALGORITHMS.md` §9). Training: 512
steps/s per seed with 6 seeds sharing the GPU, 4.1 h per 7.5 M steps (Research log §13).

**Headline.** S5, 12 seeds, all kept: A-QMIX 113.0 ± 13.0, A-QMIX + memory + map + radio 125.3 ± 6.7
(`results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt`, was `results_v42/v42_12_compare_S5.txt`).

---

### 4.3 COPA (coach-player baseline)

**What it does.** A centralised coach sees the whole state and, every 4 steps, sends each agent a 128-number strategy
vector $z_i$. The agent is A-QMIX with $z_i$ appended before the Q-head. A variational regulariser forces the strategy to
be recoverable from the agent's own trajectory, so that $z_i$ means something the agent can act on. COPA is the
**centralised-information upper bound** of the project: its coach knows where every resource and the invader are, and
every agent's skills (Research log §6).

**Inputs.**
- Execution: the agent's own view (as A-QMIX) plus the last received $z_i$. The coach itself reads the full state
  $(o, e, c)$ with $M^\ast$ and broadcasts with no loss and no range limit.
- Training: the global state for the coach mixer.

**Where the learning is.**

| Module | Parameters | Trained by |
|---|---|---|
| Player (encoder, GRU, Q-head on $[g_i; z_i]$) | 399 390 | $\mathcal L_{TD}$ |
| Coach (MHA over the full state → $\mu_i$, $\log\sigma_i^2$) | 249 600 | $\mathcal L_{TD}$ twice (through $z$ into the players and through $h^c$ into the mixer weights), plus the entropy term |
| Coach mixer (four MLPs of the coach features) | 132 096 | $\mathcal L_{TD}$ |
| VI posterior $q_\xi(z \mid \tau_i)$ | 283 289 | $\mathcal L_{VI}$ |

$\mathcal L_{COPA} = \mathcal L_{TD} + \lambda_{VI}\mathcal L_{VI} - \tfrac{\lambda_{VI}}{10}\mathcal H(\mathcal N(\mu,\sigma^2))$,
$\lambda_{VI} = 10^{-3}$, two RMSprop optimisers, batch 512 windows (`docs/ALGORITHMS.md` §5).

**What is fixed.** The 4-step broadcast period; training samples $z$, evaluation uses $\mu$; the player keeps the
A-QMIX one-step-memory quirk.

**Consensus.** None. Coordination is imposed from above by an omniscient coach; there is nothing to agree on.

**Cost.** Downlink $n_t(1+128)$ floats every 4 steps, about 658 bytes per step on S5 (Research log §6). 865 steps/s per
seed with 3 seeds, 2.4 h per 7.5 M steps (Research log §13).

**Headline.** S5, 12 seeds, all kept: 164.9 ± 14.6, first of every method
(`results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt`). Not deployable as is: the coach needs the global state.

---

### 4.4 DyCon v4: explicit jobs, explicit map, averaged plan

**What it does.** Each agent keeps an explicit map of the 8 landmarks (Part 3.9) and **its own copy of a plan**
$L_i \in \mathbb R^{N\times 5}$: row $j$ holds agent $i$'s logits for "agent $j$ does job $t$", over five named jobs
(harvest red, green, blue; intercept; scout). For $K = 3$ rounds per step the agents exchange their copies and maps over
the lossy radio, average the copies with learned attention weights and merge the maps freshest-wins. Each agent then
takes its own job from its own row and turns the plan into one target with a **fixed decoding rule** (same-colour
harvesters are matched to different resources, scouts spread on a ring). The Q-head reads the memory, the job and the
target features. **Why:** v2's latent roles stayed uniform (Research log §10.4) and carried no information; named
jobs with an explicit target give the plan a meaning the Q-head can use (`docs/ALGORITHMS.md` §7).

**Inputs.**
- Execution: the local view; the own map (rule-based, Part 3.9); per round, from each heard neighbour, $(l, c_l, \psi_l,$
  plan rows with ages$, \mathrm{alive}_l)$ where $\psi_l$ = position, held colour and the map (46 numbers,
  `dycon4/tasks.py:31`, `:166`).
- Training: the global state (mixer), the global mask for nothing else (v4's plan losses are local).

**One step of agent $i$** (`dycon4/agent.py: V4Agent.forward_step`, line 95; `docs/ALGORITHMS.md` §7.1).
1. Encode with the characteristics **zeroed** in the encoder (`v4.c_in_encoder: false`, `dycon4/config/defaults.yaml:5`).
   **Why:** the user wanted $c$ to act only through the plan (who should do what), not as a second hidden channel.
2. Update the own map from observation (`tasks.observe`, `dycon4/tasks.py:116`).
3. **Warm-started proposal** on every row $j$ with a cached direct contact:
   $L^{(0)}_i[j] = 0.7\,L^{(K,t-1)}_i[j] + 0.3\, s_{ij\cdot}$, with the per-job scorer
   $s_{ijt} = w_2^\top\mathrm{ReLU}(W_e e_i + W_c c_j + W_f f_{ijt}) + b_2$ over 12 hand-built features per job
   (`dycon4/consensus.py:53-63`, `dycon4/tasks.py:235`). One scorer serves all jobs; the job one-hot is a feature.
4. **K = 3 rounds** (`dycon/modules/consensus.py: round`, line 224): receiver $i$ attends over the senders with
   query $W_q e_i$ and key $W_k[c_l; \psi_l]$, renormalises per row over the senders holding that row, and updates
   $L_i[j] \leftarrow 0.5\, L_i[j] + 0.5\, \bar L_i[j]$; its own row also gets $+0.5\, f_{loc}(e_i)$ in every round.
   After every round the maps received directly are merged (`tasks.merge`, `dycon4/tasks.py:178`).
5. Rows older than 3 steps expire (`dycon/modules/consensus.py: expire`, line 270): this is how a leaver disappears.
6. Masked plan $P_i[j] = \mathrm{softmax}(L_i[j]/T_r)$ over the available jobs (`tasks.availability`,
   `dycon4/tasks.py:218`); $z_i = P_i[i]$.
7. **Decoding** (`tasks.decode_targets`, `dycon4/tasks.py:275`): agreed job per row = argmax; carriers go home;
   same-colour harvesters are matched to resources by greedy nearest pairs; intercept aims one step ahead of the
   invader; scouts take evenly spaced points on a ring of radius 0.7. Output: target features
   $\tau_i = [x^\star - p_i;\ \lVert x^\star - p_i\rVert;\ \text{known};\ \text{age}/10]$.
8. $h_i = \mathrm{GRU}([e_i; a^{prev}_i; z^{prev}_i], h_i^{prev})$ carried across steps, and
   $Q_i = \mathrm{MLP}([h_i; z_i; \tau_i])$ (`dycon4/agent.py:76-77`, `:171`).

**Where the learning is.**

| Learned module | Parameters | Trained by |
|---|---|---|
| Encoder | 250 240 | $\mathcal L_{TD}$; the plan losses through $e_i$ |
| Per-job scorer $g_\theta$ | 18 689 | $\mathcal L_{TD}$ through $z_i$ and the averaged rows; $\mathcal L_{job}$; $\mathcal L_{acc}$, $\mathcal L_{coh}$, $\mathcal L_{MI}$ |
| Local term $f_{loc}$ | 17 157 | as the scorer |
| Consensus attention (query, key) | 16 512 + 6 528 | as the scorer |
| GRU | 102 912 | $\mathcal L_{TD}$ |
| Q-head | 18 437 | $\mathcal L_{TD}$ only ($\mathcal L_{job}$ uses it detached) |
| Role posterior $q_\phi$ (for $\mathcal L_{MI}$) | 349 957 | $\mathcal L_{MI}$ |
| Diagnostic colour head | 18 180 | $\mathcal L_{target}$ on detached inputs (never acts) |

$\mathcal L = \mathcal L_{TD} + 0.01\,\mathcal L_{acc} + 0.001\,\mathcal L_{MI} + 0.01\,\mathcal L_{coh} + 0.1\,\mathcal L_{job}$
(`docs/ALGORITHMS.md` §7.2; $\mathcal L_{bal}$ and the div / cap losses are off, `dycon4/config/v4.yaml:12-13`).
- $\mathcal L_{acc}$ pulls the copies of the same row held by connected agents together (Jensen-Shannon), $\mathcal L_{coh}$
  penalises job changes except near events, $\mathcal L_{MI}$ asks that the own job be recoverable from the agent's next
  4 steps (Research log §7.7).
- **$\mathcal L_{job}$ is the loss that makes the plan work** (`dycon4/agent.py:172-174`, `job_loss` at line 218).
  TD alone never rewards picking a better job: the first v4 campaign collapsed to "scout" for every agent. So each
  job's target $\tau_t$ is decoded separately (`tasks.candidate_taus`, `dycon4/tasks.py:360`), the detached critic
  scores it, $V_i(t) = \max_a Q_i([h_i; z_i; \tau_t])$, and the own row is pulled towards
  $\mathrm{softmax}_t(V_i(t))$ by cross-entropy. The gradient $(P_i[i] - q_i)/T_r$ stays large even on a saturated row
  (`docs/ALGORITHMS.md` §7.2).
- Gradient paths: the whole consensus is differentiable, so the TD gradient reaches the scorer, $f_{loc}$ and the
  attention of the receiver and, through the averaged rows, of the senders (Research log §7.5). The map, ψ, the
  availability and the decoding have no parameters and pass no gradient; $\tau_i$ is an input, not differentiated.

**What is fixed.** The map and its merge (Part 3.9); ψ (no learned $W_\psi$); the five jobs and their availability;
the 12 scorer features; the decoding rule; the warm-start weight 0.7, the step sizes 0.5, the expiry of 3 steps; job
exploration (with probability ε the own job is drawn uniformly among the available ones, `dycon4/tasks.py:396`).

**Consensus.** Approximate agreement by learned weighted averaging of plan logits. Three rounds of averaging contract
the copies of a row towards each other but do not make them equal, and the local term $f_{loc}$ keeps pushing each
agent's own row with its own evidence. Two agents can therefore decode different assignments from slightly different
copies. In the trained policies the consensus carries little, and how little depends on the outlier rule. v4 without
consensus (`+v4A_noCons`, ε = 0, trained so) scored 130.0 ± 11.2 against 134.1 ± 14.7 with all 12 seeds kept (−4.1,
p = 0.453, Welch; section "All seeds" of `ablations/v4/noplanQ/data/noplanq_compare_S5.txt`, was
`results_v4/noplanq_compare_S5.txt`), but 126.2 ± 7.6 against 138.3 ± 12.0 with the 2 outlying seeds per run removed
(−12.1, p = 0.017; `results/2026-12-06_seeds12/data/seeds12_compare_S5.txt`, was `results_v4/seeds12_compare_S5.txt`,
which holds only the trimmed tables; both read in Research log §15). The all-seeds reading is the one the project uses
(Part 5). The complementarity of v4's targets comes from the decoding's greedy matching, not from the consensus
(Research log §16.4).

**Cost.** Agent 448 655 parameters, mixer 998 400, posterior 349 957 (`docs/ALGORITHMS.md` §7.2). Message per round
and agent $1 + 4 + 46 + 5\,\lvert S_i\rvert$ floats; with 5 agents holding 5 rows, $4\cdot3\cdot5\cdot76$ = 4560 bytes
per step (`docs/ALGORITHMS.md` §7.2); measured 4524 bytes per step on S5 over 3 seeds (Research log §23.2). Training 5.6 h
per seed with 5 in parallel, about 10 GB host RAM per training, 36 KB per replay window (Research log §23.5).

**Headline.** S5, 12 seeds, all kept: 134.1 ± 14.7 (section "All seeds" of
`results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt`, was `results_v42/v42_12_compare_S5.txt`); 138.3 ± 12.0
with 2 outlying seeds removed (`results/2026-12-06_seeds12/data/seeds12_compare_S5.txt`).

**Ablation switches** of v4 (`docs/ALGORITHMS.md` §7.3; results in Part 6): GRU reset every k steps; replanning every T
steps or on events; `plan_to_q: false` (noplanQ: the plan reaches no input of the Q-head); `aux_q: true` (auxQ: an
auxiliary plan-aware critic). Together noplanQ (114.7) and auxQ (117.4) showed that the plan helps because the agents
**see** the targets while they learn, not because of the $\mathcal L_{job}$ signal (Research log §17-§18, §21).

---

### 4.5 DyCon v4.2: claim tables, max fusion, teammates' intentions in the critic

**What it does.** v4.2 keeps everything of v4 below the plan (encoder, map, merge, GRU, jobs, availability, decoding,
job exploration) and replaces the averaged plan with a **claim table**. For every agent $j$ it knows, agent $i$ holds
one claim: (job $a$, certainty $p$, claimant $s$, version, age). Claims are fused by the maximum, not averaged, so
after the rounds an agent holds *one* claimant's job for each teammate, not a blend. The critic also reads a context
vector over the teammates' claims. **Why** (Research log §23.1): max fusion was expected to give exact agreement per agent within
the hops covered, where averaging gives only approximate agreement. This is not confirmed: v4.2's job-conflict rate is **higher**
than v4's (0.258 against 0.119 on 12 seeds; without delay 0.122 against 0.074). Also, the critic should see what the teammates
intend, so that "intercept while a teammate surely intercepts" gets the low value the team reward gives it. The design
is `docs/DYCON42_FEASIBILITY.md`; the code is `dycon42/explicit.py: V42Agent` over `dycon42/agent.py: V42LatentAgent`.

**Inputs.**
- Execution: the local view, the own map, and per round from each heard neighbour the message
  $(L, \text{known}, \text{age}, c, \psi, \text{alive})$ (`dycon42/agent.py:247`). $L$ is the claim table, encoded
  as $[p\cdot\mathrm{onehot}(a);\ s+1;\ \text{ver}]$ per row (`dycon42/belief.py:24-28`); ψ is v4's 46 numbers plus a
  per-step priority drawn by hash, 47 in total (`dycon42/agent.py:46`, `:203-204`).
- Training: the global state (mixer), the intent label (the map entry the agent reaches 12 steps later, from the
  simulator in hindsight, `dycon42/config/defaults.yaml:19-21`).

**One step of agent $i$** (`dycon42/agent.py: forward_step`, lines 181-359; config `dycon42/config/v42.yaml` with
`v42.fixed_rounds: true`, `consensus.K: 3`).
1. Encode, observe into the map, build ψ (as v4).
2. **Round 0, local data only.** Own proposal $\ell_{ii} = \pi_{self}(e_i, h_i^{t-1}, z_i^{t-1})$; prediction of every
   teammate it has a cached contact with, $\ell_{ij} = \pi_{pred}(e_i, p_j - p_i, \text{hold}_j, c_j, \text{previous claim},
   \text{age})$ (`dycon42/agent.py:217-218`, features at `:157-165`). Unavailable jobs are masked. Each claim gets
   $a$ = argmax and $p$ = its softmax probability at temperature 1 (`:220-221`); an explored own job is claimed with
   $p = 1$ (`:225-230`). The new claims are fused with the held ones (`fuse_with`, `:167-178`).
3. **Three rounds, every agent sends in each** (`:246-302`). Round 1: fuse. Round 2: fuse, then **respond**:
   $\ell_{ii} \leftarrow \ell_{ii}^{(0)} + \Delta_{self}(e_i, h_i^{t-1}, t, \tau_t, \mathrm{ctx}_i(t), \text{held own claim})$,
   re-issued as a new own claim only if it changes the job or moves $p$ by more than 0.01 (`:283-297`,
   `respond` at `:361-379`). Round 3: fuse (announce).
4. **Fusion** (`dycon42/belief.py: fuse`, lines 39-60): per column, each claimant counts only with its freshest claim;
   the winner has the largest $p\,\gamma^{age}$, $\gamma = 0.9$; exact ties go to the priority of the agent the
   candidate came through. The own column is fused too, so a more certain teammate can decide $i$'s job.
5. **Commit**: the own job is the diagonal claim (`dycon42/agent.py:314`). Its target comes from v4's decoding run on
   the claim table, for every candidate own job (`dycon42/explicit.py: own_decode`).
6. **Act**: $Q_i = \mathrm{MLP}([h_i;\ \mathrm{onehot}(a_i);\ \tau_i;\ \mathrm{ctx}_i(a_i)])$ (`:325`), with
   $\mathrm{ctx}_i(t)$ an attention from $(t, \text{its map entry}, e_i)$ over teammate tokens (claimed job, $p$,
   decoded target, map entry, priority bit, held item) (`:126-155`).

**Where the learning is.** Parameter counts were computed for this report (2026-12-18) by building the agents on CPU
in the container and summing `p.numel()` over each child module: `dycon43.install.install()`, then
`V42Agent(load('dycon42/config/v42.yaml', dict(device='cpu')), dycon42/tests/common.py: DIMS)` and the same for
`V43Agent` with `dycon43/config/v43.yaml`. Anyone can repeat it with these four lines; no result file holds them.
Source added 2026-12-18: the same computation as a script, `scripts/oneoff/count_params_20261218.py` (run in the
container, CPU only: `CUDA_VISIBLE_DEVICES= python3 -B scripts/oneoff/count_params_20261218.py`), which writes the
per-module counts and totals of both agents to `docs/data/param_counts_v42_v43.txt` (run 2026-12-18; it reproduces 551 674 / 512 377 / 39 297). The mixer's 998 400 is not in
that file (it is built by the learner, `dycon/learner.py:238`).

| Learned module | Built at | Parameters | Trained by |
|---|---|---|---|
| Encoder | `dycon42/v5_agent.py:53` | 250 240 | $\mathcal L_{TD}$; $\mathcal L_{job}$, $\mathcal L_{pred}$, $\mathcal L_{int}$ through $e_i$ |
| GRU | `dycon42/v5_agent.py:60` | 102 912 | $\mathcal L_{TD}$ |
| Own proposal $\pi_{self}$ | `dycon42/agent.py:94` | 34 181 | $\mathcal L_{job}$, $\mathcal L_{int}$ |
| Teammate prediction $\pi_{pred}$ | `dycon42/agent.py:95` | 19 333 | $\mathcal L_{pred}$ |
| Response $\Delta_{self}$ (zero at initialisation, `:101-102`) | `dycon42/agent.py:100` | 39 297 | $\mathcal L_{job}$ (on the final logits), $\mathcal L_{int}$ |
| Context attention ctx (q, k, v) | `dycon42/agent.py:97-99` | 6 240 | $\mathcal L_{TD}$ |
| Q-head | `dycon42/agent.py:103` | 22 533 | $\mathcal L_{TD}$ |
| Diagnostic colour head | `dycon42/v5_agent.py:63` | 18 180 | $\mathcal L_{target}$ only |
| A-QMIX mixer | `dycon/learner.py:238` | 998 400 | $\mathcal L_{TD}$ |

The agent module totals 551 674 parameters. Of these, **58 758 belong to v4's consensus module** (scorer, $f_{loc}$,
attention), which v4.2 builds but never calls: its forward step uses only the parameter-free `prepare`,
`select_inbox`, `join_hidden` and `expire` of that module (`dycon42/agent.py:205`, `:249`, `:252`, `:307`). Those
parameters receive no gradient.

Loss: $\mathcal L_{TD} + 0.1\,\mathcal L_{job} + 0.1\,\mathcal L_{pred} + 0.1\,\mathcal L_{int}$
(`dycon42/config/defaults.yaml:17-19`, summed at `dycon42/install.py:254`; `v42_losses` at `dycon42/agent.py:382-426`).
v4's plan losses ($\mathcal L_{acc}$, $\mathcal L_{MI}$, $\mathcal L_{coh}$, balance, div, cap, v4's $\mathcal L_{job}$) are off.
- **Value target** $\pi^\ast_i = \mathrm{softmax}_t(V_i(t \mid \mathrm{ctx}_i(t))/\beta)$, $V_i(t) = \max_a Q_i$ with
  job $t$'s decoded target and context, computed with no gradient over the available jobs (`:327-334`).
- $\mathcal L_{job} = \tfrac12[\mathrm{CE}(\ell^{(0)}_{ii}, \pi^\ast_i) + \mathrm{CE}(\ell^{final}_{ii}, \pi^\ast_i)]$
  (`:403-405`, `:412`).
- $\mathcal L_{pred} = \mathrm{CE}(\ell^{(0)}_{ij}, \pi^\ast_j)$ on the pairs where $i$ heard $j$ in the step
  (`:407-410`). **Why the common target:** predicting $j$'s committed job instead would be a self-fulfilling loop,
  because a confident prediction can itself decide $j$'s job through the fusion.
- $\mathcal L_{int}$: the likelihood that the own job's decoded entry is the entry actually reached 12 steps later
  (`:413-424`). It was meant to ground the claim in what the agent then does. **It does not do so:** the labels miss 98 to
  99 % of the pick-ups, because a resource moves away in the step in which it is taken, and about 96 % of all robot-steps
  have no label. What remains is mostly "reached home" (problem 31, Part 7.2).
- **Gradient paths.** Claims are discrete and messages are detached between agents (`dycon42/agent.py:21`), so the TD
  gradient never reaches $\pi_{self}$, $\pi_{pred}$ or $\Delta_{self}$: the job enters the Q-head as a one-hot and the
  target as a decoded input. These three modules learn only from $\mathcal L_{job}$, $\mathcal L_{pred}$ and
  $\mathcal L_{int}$, i.e. from the critic's opinion of each job and from hindsight. This is the main structural
  difference from v4, where TD flowed through the averaged logits.

**What is fixed.** Everything v4 fixes (map, merge, ψ, jobs, availability, decoding, expiry), plus the fusion rule
(maximum of $p\,\gamma^{age}$), the number and roles of the rounds, the priority hash, and the 0.01 re-issue threshold.

**Consensus.** Max fusion of discrete claims, with one learned step inside: the response $\Delta_{self}$ in round 2
re-scores the agent's own job after it has seen the teammates' claims. Because $\Delta_{self}$ can change an agent's
claim in the middle of the rounds, and because ties are broken by the route a claim came through, nothing guarantees
that two neighbours end a step with the same table (`docs/ALGORITHMS.md` §15, "Why").

**Cost.** Message per round 67 numbers for N = 5 (72 in the last round), against v4's 86 (Research log §23.1). M7
computed with v4's formula: 4573 bytes per step over 3 seeds (Research log §23.2). About 460 steps/s per seed with 2 in
parallel, 4.6-4.7 h per seed; about 11.3 GB host RAM per training; replay windows stored as float16, 19.5 KB each
(`dycon42/install.py:35-47`; Research log §23.5).

**Headline.** S5, 12 seeds: 144.6 ± 10.2 against v4's 134.1 on the same seeds, paired +10.6 (p = 0.023)
(`results/2026-12-16_v42-seeds12/data/v42_12_vs_v4_paired.txt`, was `results_v42/v42_12_vs_v4_paired.txt`). The
learned claim exchange itself is not what wins: with no claims exchanged (maps still merged), the 6-seed arm scored
152.6 against 150.7, paired +1.9 (p = 0.698) (`ablations/v4.2/noCons/data/v42_noCons_paired.txt`, was
`results_v42/v42_noCons_paired.txt`). Part 6 discusses what this implies.

**Ablation switches of v4.2** (all in `dycon42/config/`; each arm changes one thing against `dycon42/config/v42.yaml`
and is tested paired against `tr_A_v42` on the same 6 seeds; the plan, the reason for each arm and its expected
effect are in `docs/ABLATION_PLAN_LEARNING_LAYERS.md` §3-§4; results in Part 6.10-6.14).
- `noCons` (`v42.exchange_claims: false`, `dycon42/agent.py:104`, `:261`): teammates' claims never enter the fusion,
  maps still merged. Done: +1.9, p = 0.698 (above).
- `lmerge`: the learned map merge (`dycon42/lmerge.py`) with its loss $\mathcal L_{map}$ instead of freshest-wins. Done:
  144.5 against 150.7, paired −6.2 (sd 8.7, p = 0.139); the rule merge is kept
  (`ablations/v4.2/lmerge/data/v42_lmerge_paired.txt` by the reorganisation script's rule for loose `v42_<arm>_*`
  files, `docs/ABLATION_PLAN_LEARNING_LAYERS.md` header; was `results_v42/v42_lmerge_paired.txt`).
- `noMap` (user arm added to campaign 2026-12-17 on 2026-12-18, done): `v4.share_map: false`, so each agent
  keeps only its own sightings; messages, ψ and the claim exchange are unchanged, the opposite of `noCons`. Its config
  `dycon42/config/v42_noMap.yaml` exists only in the live tree (the switch is read at `dycon42/v5_agent.py:42` and acted on
  at `dycon42/agent.py:279`); run folder `results_v42/tr_A_v42_noMap` in the live tree, to go to
  `ablations/v4.2/noMap/data/` (`docs/ABLATION_PLAN_LEARNING_LAYERS.md` §3.3 (b)). Update 20:12 JST: finished at
  18:59; 138.1 ± 10.4 against 150.7, paired −12.6 (sd 14.0, p = 0.077), Welch p = 0.033
  (`ablations/v4.2/noMap/data/v42_noMap_paired.txt`, by rule; was `results_v42/v42_noMap_paired.txt`; Part 6.10).
- `noMapMem` (this branch; renamed from `noMap` on 2026-12-18 to avoid the clash of tags,
  `docs/ABLATION_PLAN_LEARNING_LAYERS.md` §5.1): map **memory** off, all map lifetimes 0, so the map holds only this
  step's sightings and what this step's messages bring (`dycon42/config/v42_noMapMem.yaml`). Not the same question as
  `noMap`: `noMap` removes the sharing and keeps the memory, `noMapMem` keeps the sharing and removes the memory.
- `K5` (5 rounds: fuse / respond ×3 / announce; done, −0.3, Part 6.10), the 9 coefficient arms (`dycon42/config/arms/`,
  $\lambda_{job}$, $\lambda_{pred}$, $\lambda_{int}$ ∈ {0, 0.2, 0.3}; done, Part 6.13; `archive/scripts/chain_20261217.sh:103-112`), and the chain arms
  `noGRU`, `noMem`, `noPred`, `flatCert` ($p = 1$ for every claim), `noCtxQ`, `vdn` (`scripts/chain_ablations_20261217.sh`;
  done 2026-12-27, Part 6.15).

**v4.2 latent (archived).** The same consensus on five *latent* jobs with a learned public decoder (job → map entry)
was the first version (then called "v6"). It failed the user's homogeneity gate after 3 seeds (same-target pairs 0.47
against the bar 0.25; `archive/v5/data/gate_3seeds.txt`, was `results_v42/gate_3seeds.txt`) and scored 132.9 ± 10.5 on
S5 (`archive/v5/data/v42_latent_compare_S5.txt`, was `results_v42/v42_latent_compare_S5.txt`). It is archived with v5;
`v42.jobs: latent` is refused (`dycon42/agent.py:435-436`), and its class stays only as the base of v4.2.

---

### 4.6 DyCon v4.3: v4.2 with a fixed, proven consensus rule

**What it does.** v4.3 is v4.2 with the learned part of the rounds removed. Round 0 is unchanged and still learned:
own proposal, teammate predictions, their softmax certainties. After round 0, every agent sends its whole claim table
in each of the $K = 3$ rounds and keeps, per column, the **maximum under a fixed total order**. There is no response,
no announce round and no dynamic stop. **Why** (user, 2026-12-17: "a consensus that is a set rule, not learned, with
a proven convergence", `dycon43/CHANGELOG.md`): with a fixed rule the agreement can be proven, and v4.2's noCons arm had
just shown that v4.2's learned exchange gave no measurable gain (§4.5). v4.3 tests whether the agreement itself needs
to be learned (Part 1.7). Code: `dycon43/agent.py: V43Agent` (subclass of `V42Agent`), `dycon43/consensus.py`; config
`dycon43/config/v43.yaml`.

**Inputs.** Identical to v4.2 (`dycon43/agent.py:97`: the same message keys); mode A local keys only
(`dycon43/agent.py:43-45`). Training: the global state for the mixer, the intent labels.

**One step of agent $i$** (`dycon43/agent.py: forward_step`, lines 40-183).
1. Encode, observe, build ψ with the per-step priority (`:46-67`), as v4.2.
2. **Round 0 (learned, as v4.2).** $\ell_{ii} = \pi_{self}(e_i, h^{t-1}_i, z^{t-1}_i)$ and $\ell_{ij} = \pi_{pred}(\cdot)$
   (`:72-73`); $a$ = argmax, $p$ = softmax probability (`:75-76`); an explored own job is claimed with $p = 1$
   (`:78-82`). New in v4.3: the claim's version field carries **the claimant's priority of this step** (`:85`), so the
   priority travels with the claim. The new claims are fused with the held ones by v4.2's `fuse_with` (`:87`): per
   claimant only its freshest claim counts, the rest by $p\,\gamma^{age}$. This is the only place where $\gamma$ still
   acts (`dycon43/config/v43.yaml`, header).
3. **Rounds 1..3 (fixed rule).** In every round every agent sends $(C, \text{known}, \text{age}, c, \psi, \text{alive})$
   (`:96-99`). Agent $i$ collects, per column $j$, its own held claim and the claims of every sender whose message
   arrived in this round, with the received ages increased by the message delay (`:107-112`), and keeps the maximum
   under the order $\kappa$ below (`dycon43/consensus.py: fuse`, lines 46-63, called at `dycon43/agent.py:115-118`).
   Caches and maps are updated as in v4.2 (`:120-127`).
4. Rows older than 3 steps expire (`:136`).
5. **Commit**: the own job is the diagonal claim $C_i[i]$ (`:139-141`); its target comes from v4's fixed decoding.
6. **Act**: $Q_i = \mathrm{MLP}([h_i; \mathrm{onehot}(a_i); \tau_i; \mathrm{ctx}_i(a_i)])$ (`:150`), as v4.2.

**The total order: freshness first.** A claim is $c = (a, p, s, v, \text{age})$: job, certainty, claimant, the
claimant's priority when it made the claim, age. Claims are ranked by the lexicographic key, most significant first,
larger wins (`dycon43/consensus.py: order_keys`, lines 40-43):

$$
\kappa(c) = (-\text{age},\ p,\ v,\ s,\ a).
$$

- A younger claim always wins. Among claims of the same age the larger $p$ wins. Priority, claimant index and job
  only break exact ties. An empty entry loses to every claim (`fuse`, line 57).
- The key contains every field of a claim, so two different claims never have the same key: $\kappa$ is a **total
  order**, and $\max_\kappa$ is associative, commutative and idempotent (a semilattice). These three laws are the whole
  reason the proof below works; any order with them would do.
- There is no $\gamma$ in the key and no tie-break by the route a claim came through: a route tie-break would make the
  result depend on the order in which candidates are fused, which breaks associativity.

**Why freshness first, not certainty first** (user decision 2026-12-18, `dycon43/consensus.py:17-22`). The first key
was $(p\,\gamma^{age}, v, s, -\text{age}, a, p)$. A reviewer found that it let an old certain claim beat a fresh one:
the teammates relay an agent's own claim of the previous step back to it, for example an explored job claimed with
$p = 1$, now scoring $1 \cdot 0.9 = 0.9$, and it beats the agent's fresh round-0 proposal whenever that has $p < 0.9$.
The agent then commits to a job it no longer proposes. Under freshness first, a claim made in this step (age 0) beats
every older claim about the same agent, whatever its $p$, in the rounds 1..3 (round 0 keeps v4.2's rule; see
"A residual stale-claim case in round 0" below) (test `test_relayed_old_own_claim_does_not_beat_the_fresh_proposal`,
`dycon43/tests/test_v43.py:283`). $p$ still decides among claims of the same age, i.e. between an agent's own
proposal and its teammates' predictions of it made in this step, so a more certain teammate can still decide an
agent's job, as in v4.2.

**Theorem** (`dycon43/consensus.py:24-33`). *Assumptions*, during one step's rounds:
(a) every agent sends its whole table in every round; (b) the receive graph $G$ is the same in every round and
undirected; (c) there is no message delay, so ages do not change while a claim is relayed. Let $C^{(0)}_l[j]$ be agent
$l$'s claim about $j$ after round 0, and $d(i, l)$ the hop distance in $G$. Then after $r$ rounds

$$
C^{(r)}_i[j] = \max_\kappa \{\, C^{(0)}_l[j] \;:\; d(i, l) \le r \,\}\qquad \text{for every agent } i \text{ and every column } j .
$$

*Proof* (induction on $r$). For $r = 0$ the ball of radius 0 around $i$ is $\{i\}$, and the statement is the
definition. Assume it for $r$. One round sets
$C^{(r+1)}_i[j] = \max_\kappa \{ C^{(r)}_l[j] : l = i \text{ or } l \text{ a neighbour of } i \}$: the own held claim is
always one of the candidates (`dycon43/agent.py:116-117`, the `cat(h_, r_)` puts the held claim first), and by (c) a
relayed claim arrives with its age unchanged, so it is the same element of the order. By the induction hypothesis each
$C^{(r)}_l[j]$ is the maximum over the ball of radius $r$ around $l$. The union of these balls over $l \in \{i\} \cup
N(i)$ is exactly the ball of radius $r + 1$ around $i$. Because $\max_\kappa$ is associative, commutative and
idempotent, the maximum of the maxima of overlapping sets is the maximum over their union. $\square$

*Consequence.* After $D$ rounds, $D$ the diameter of $i$'s connected component, the ball around every member is the
whole component, so **every agent of the component holds the same table**, column by column: the component's
maximum. In particular each agent knows exactly which job every teammate of its component commits to, since a
teammate's committed job is its own diagonal entry, which is the agreed column. The requirement is $D \le K = 3$. The
expiry after the rounds acts on the agreed ages, so it keeps the tables equal. Since any connected graph on $n$
vertices has diameter at most $n - 1$, components of up to 4 agents always satisfy it; only components of 5 or 6
agents in a chain-like formation can violate it (Part 2.10).

*Extension, for packet loss (derived for this report by the same induction; not in the code docstring).* Let $G_k$ be
the directed receive graph of round $k$ (edge $l \to i$ if $i$ received $l$'s round-$k$ message) and call $l$
*$r$-reachable* from $i$ if there is a chain $l = v_0 \to v_1 \to \dots \to v_q = i$ whose hops use strictly increasing
rounds $\le r$. With (a) and (c), $C^{(r)}_i[j]$ is the maximum over the $r$-reachable agents. Within a step a table
never gets worse from round to round (the held claim is always a candidate, `dycon43/agent.py:115-119`); compared with
a loss-free step it can only be equal or worse, because loss shrinks the set of claims that reach $i$.
Agreement in a component still holds whenever every member is 3-reachable from the holder of each column's maximum;
it is only no longer guaranteed.

**What breaks the theorem in this environment.**
- **Packet loss.** Every directed message of every round is dropped independently with a per-episode probability
  $p \sim U(0, 0.3)$ (`dycon/config/dycon.yaml:46`, `dycon/comm.py:78`). The graph then changes from round to round and
  can be one-way, so (b) fails in most steps of a lossy episode; the extension above says what is left.
- **Delay.** The delay is drawn per episode from $\{0, 1, 2\}$ (`dycon/config/dycon.yaml:47`,
  `dycon/env/scenario.py:267`). With $d \ge 1$ the round-$k$ inbox is the sender's round-$k$ table of $d$ steps
  earlier (`dycon/modules/consensus.py: select_inbox`, lines 132-148), with every age increased by $d$
  (`dycon43/agent.py:112`). This violates (c), and with freshness first it has a sharp consequence (a reading of the
  code, not measured yet): every received claim is at least $d$ steps old, so it loses to any age-0 claim the receiver
  already holds for that column. After round 0 the receiver holds an age-0 claim on its own column (its proposal,
  except in the residual case below) and on every teammate column where its fresh prediction survived round 0.
  Predictions are made for all teammates with a cached contact (`dycon43/agent.py:83`), but round 0 fuses them with the
  held claims by v4.2's $p\,\gamma^{age}$ rule, so a held claim of the previous step (for example the teammate's own
  claim, $p = 0.95$, score 0.855) beats a weak fresh prediction ($p = 0.6$) and stays, with age 1; in that column a
  received claim of the same age can still win on $p$. **So in a delayed episode the rounds cannot change the columns
  that hold an age-0 claim after round 0: each agent commits to its own proposal and keeps the predictions of its
  teammates that survived round 0**, which is close to the noCons regime with predictions. Received claims decide only
  the other columns. In expectation two episodes in three have $d \ge 1$ (the delay is drawn uniformly,
  `rng.choice` at `dycon/env/scenario.py:267`). v4.2's $p\,\gamma^{age}$ in the rounds would instead let a delayed,
  confident own claim of a teammate beat a weak prediction.
- **Diameter above 3**, possible only in components of 5 or 6 agents.
- **A residual stale-claim case in round 0** (found while writing this part; checked numerically, not covered by a
  test). Round 0 still uses v4.2's `fuse_with` (`dycon43/agent.py:87`, `dycon42/agent.py:167-178`), which drops only the
  *same claimant's* older claim. If $i$'s held diagonal is a teammate's claim of the previous step (it can be: a more
  certain teammate's prediction wins the column under freshness first), that claim, now age 1, competes with $i$'s
  fresh proposal by $p\,\gamma^{age}$. A held teammate claim with $p = 0.99$ (score 0.891) beats a fresh own proposal
  with $p = 0.85$: calling `V42LatentAgent.fuse_with` (with $\gamma = 0.9$) on exactly these two candidates (held: job 2,
  $p = 0.99$, claimant 1, age 1; new: job 4, $p = 0.85$, claimant 0, age 0) keeps the teammate's claim (job 2,
  claimant 1, age 1) and discards the fresh proposal (run on CPU in the container on 2026-12-18 for this report; no
  file holds the output). The fresh proposal then never enters the rounds. If a neighbour's age-0 prediction of $i$
  reaches $i$ in this step, it wins column $i$; if none does (no neighbour, the neighbour's own round 0 kept an older
  claim, or a delayed episode), $i$ commits to the step-old teammate claim. This is the reviewer's case reached through
  round 0 instead of the rounds. It does not affect the theorem (agreement), only which claim is agreed on. A fix
  would apply the freshness-first order in round 0 too, at least on the diagonal; it is not in the code
  (open problem, Part 7). **Fixed 2026-12-18:** `V43Agent.fuse_with` (`dycon43/agent.py`) now applies the freshness-first order in round 0 too; test `test_round0_fresh_proposal_beats_held_stale_claim`.
- **The theorem covers the claim tables, not the maps.** The target of a job is decoded from each agent's own map and
  its cached teammate positions (`dycon43/agent.py:144`). Two agents that agree on every job can still decode different
  targets if their maps differ, and the map merge has no agreement guarantee.

**Runtime counters** (`dycon43/consensus.py: comm_stats`, lines 77-98, called with no gradient at
`dycon43/agent.py:133-134`).
- `diam_gt_K`: some connected component of the step has a diameter larger than $K$ (`:94`).
- `cons_disagree`: two alive agents of one component hold different (job, claimant) tables after the rounds (`:95-98`).
- Both are computed on the **round-0 graph made undirected** (`heard0`, `:105`; `reach` symmetrises, `:70`), so a
  disagreement is counted whatever its cause (diameter, loss in a later round, delay), and the components are those of
  round 0. They are returned in `aux` for every step and, averaged over the replayed window steps, logged as training
  metrics (`dycon43/install.py:124-138`). They are recorded only while the learner replays windows
  (`dycon43/agent.py:152`, `:163`), not during acting.

**Where the learning is.** Everything of v4.2 except $\Delta_{self}$.

| Learned module | Parameters | Trained by | Change from v4.2 |
|---|---|---|---|
| Encoder | 250 240 | $\mathcal L_{TD}$; $\mathcal L_{job}$, $\mathcal L_{pred}$, $\mathcal L_{int}$ through $e_i$ | none |
| GRU | 102 912 | $\mathcal L_{TD}$ | none |
| Own proposal $\pi_{self}$ | 34 181 | $\mathcal L_{job}$ (round 0 only), $\mathcal L_{int}$ | now the only source of the own claim, so it carries all of $\mathcal L_{int}$ |
| Teammate prediction $\pi_{pred}$ | 19 333 | $\mathcal L_{pred}$ | none |
| Certainties $p$ | 0 (softmax of the two above) | through $\pi_{self}$, $\pi_{pred}$ | now decide the fusion among same-age claims with no learned correction |
| Context attention ctx | 6 240 | $\mathcal L_{TD}$ | none |
| Q-head | 22 533 | $\mathcal L_{TD}$ | none |
| Mixer | 998 400 | $\mathcal L_{TD}$ | none |
| Diagnostic colour head | 18 180 | $\mathcal L_{target}$ | none |
| ~~Response $\Delta_{self}$~~ | ~~39 297~~ | — | **removed**: built, then deleted (`dycon43/agent.py:37`), so every other module keeps v4.2's seeded initialisation |

Agent module total 512 377 parameters, of which v4's unused consensus module is again 58 758 (count as in §4.5).
Loss: $\mathcal L_{TD} + 0.1\,\mathcal L_{job} + 0.1\,\mathcal L_{pred} + 0.1\,\mathcal L_{int}$, with $\mathcal L_{job}$ on the
round-0 proposal only: the stored final logits are $\ell_{ii}$ itself (`dycon43/agent.py:90`), so v4.2's average of the
two cross-entropies equals $\mathrm{CE}(\ell^{(0)}_{ii}, \pi^\ast_i)$. $\pi^\ast$ is v4.2's, computed with no gradient
(`:153-157`).

**What is fixed.** Everything v4.2 fixes, minus the response, plus the total order and the rule "every agent sends in
every round". `check_config` refuses dynamic rounds and the v4.2 ablation switches it does not implement
(`predict_teammates`, `certainty`, `q_reads_ctx`, `gru_reset_every`; `dycon43/agent.py:186-196`). Two v4.2 switches
are kept in v4.3's copy of the step and would act if set: `v42.exchange_claims` (`dycon43/agent.py:110`, the noCons
switch) and `v4.share_map` (`:125`, the noMap switch); no v4.3 arm uses them yet. A third is kept too: the learned
map merge `v42.map_merge: learned` (`self.lmerge`, used at `dycon43/agent.py:126` and `:162`), which `check_config`
does not refuse either; so three switches (exchange_claims, share_map, map_merge) still act in v4.3. $\gamma$ = 0.9 survives only inside
round 0 (above and `dycon43/config/v43.yaml`, header).

**Consensus.** Exact max-consensus under a total order, proven for loss-free, delay-free steps with component
diameter at most 3, and measured by the two counters everywhere else.

**Cost.** Messages: the same keys and the same "everyone sends in every round" as v4.2 with fixed rounds, so the same
bytes per step. Compute: one call of the response per step fewer (in v4.2 it runs `own_decode`, `mate_tokens` and the
context attention once more, `dycon42/agent.py:367-369`). Training speed and RAM not measured yet.

**Status.** Implemented with 14 tests (`dycon43/tests/test_v43.py`: the theorem on random connected graphs with
$D \le 3$, a 5-agent path that disagrees after 3 rounds and is flagged, the semilattice laws, freshness first, the
injective key, the claimant tie-break, same initialisation as v4.2, the counters, the relayed old own claim, a
training smoke test; `dycon43/CHANGELOG.md`). **Trained 2026-12-23: 139.6 ± 12.6 on S5, −11.1 against v4.2
(p = 0.086, Part 6.15).** `scripts/chain_ablations_20261217.sh` trained `tr_A_v43` (6 seeds: 1001, 1003, ..., 1011, the seeds of `tr_A_v42`) into
`ablations/v4.3/_reference/data/` and wrote the paired test against `tr_A_v42` (`v43_paired.txt`). Part 1.7 lists
how each outcome should be read, and why v4.3 − v4.2 is not a one-variable ablation (the response, the fusion key and
the $\mathcal L_{job}$ target all change).

---

### 4.7 DyCon v5: task-agnostic jobs (archived)

**What it did.** v5 replaced exactly v4's hand-coded job layer (job set, availability, scorer features, decoding) and
kept everything else of v4: encoder, map, ψ, averaged consensus, GRU, Q-head on $[h; z; \tau]$, $\mathcal L_{job}$
(Research log §16.1; `docs/ALGORITHMS.md` §10). **Why:** v4's jobs are specific to this task; the question was whether
the same coordination works when the jobs are not named by hand. Two modes:
- **Entity-based (EB, $m = 8$):** job $k$ = "serve map slot $k$"; available when the slot is known and present; target
  = the slot's position. Generic scorer features (distance, age, presence, slot one-hot, held item).
- **Fully latent (FL, $m = 5$):** unnamed jobs, always available; a learned **pointer decoder** picks a map entry per
  (agent, job), hard argmax when acting and straight-through in training, so the TD gradient reaches the decoder
  through $\tau$.

**What was learned.** v4's modules, plus FL's pointer decoder. **What was fixed.** v4's map and consensus; nothing
couples the agents' targets (no matching).

**Result and why it was archived.**
- Reward was level with v4: FL 140.2 ± 15.4 (12 seeds, +6.1 vs v4, p = 0.33, Welch) and EB 135.1 ± 10.3 (6 seeds,
  +1.0, p = 0.87) (`archive/v5/data/v5fl12_compare_S5.txt` and `archive/v5/data/v5_compare_S5.txt`, were
  `results_v5/v5fl12_compare_S5.txt`, `results_v5/v5_compare_S5.txt`).
- But the targets were **homogeneous**: free agents heading to the same target in 0.62 (FL) and 0.53 (EB) of pairs,
  against 0.18 for v4 (`results/2026-12-10_plan_homogeneity/data/homogeneity_summary.txt`, was
  `r_evals/plan_homogeneity_20261210/homogeneity_summary.txt`). Job labels were shared about equally often in v4 and
  v5, so v4's complementarity comes from the matching in `decode_targets`, not from the consensus (Research log §16.4).
- The user kept this problem open on purpose as evidence that an explicit job allocation is needed (Research log §16.4,
  §21), and archived v5 on 2026-12-17: the package is now `archive/v5/dycon5/` (not runnable from there,
  `docs/ALGORITHMS.md` §10). v4.2 latent (§4.5) was the last attempt at latent jobs and failed the same way.

---

### 4.8 Failed and deleted designs: Mag1, Mag2, Mag3, Umbra1

These four replaced the job layer by something more learned: a potential field (MAGNET, Mag1-3) or prices (UMBRA).
All packages were removed (Mag1-3 on 2026-12-17 on this branch, `docs/CHANGELOG.md`, the deletion reaches the live tree
with the merge; Umbra1 on 2026-12-16; all still in git history); the design records are
`archive/mag/MAGNET_IMPLEMENTATION.md` (was `docs/MAGNET_IMPLEMENTATION.md`, moved with `git mv` on 2026-12-18) and
`docs/UMBRA_IMPLEMENTATION.md`, and the result records go to `archive/mag/data/` (reorganisation dry run). One piece
of Mag1 survives: its intent recorder, which produces the $\mathcal L_{int}$ labels of v4.2 and v4.3, now lives in
`dycon42/install.py` (`IntentRecorder`; `docs/CHANGELOG.md`). Each is kept here as one paragraph because each failure taught something
that shaped v4.2 and v4.3.

**Mag1 (MAGNET main arm, 2026-12-11; Research log §19).** On top of v5 EB, each agent built a **potential field**
$\Phi_i(x) = \sum_e (\text{claim}_{ie} - a_{ie})\,\kappa(\lVert x - p_e\rVert)$ over the entities, where the amplitude
$a_{ie} = (\text{prior}_{ie} + 15\tanh f_A)\,u_{ie}$ mixes a hand-written reward prior with a learned correction and a
consensus-averaged importance $u$, and the claims of teammates deplete wells. The own claim row was read off the field,
and $Q_i(a) = -\beta\,\Delta\Phi_i(a) + \rho(\cdot)_a$ added a learned residual to the field's descent along each action.
Loss $\mathcal L_{TD} + 0.01\mathcal L_{acc} + 0.01\mathcal L_{res} + 0.1\mathcal L_{int}$. On reward Mag1 did well: 145.3 ± 11.8
on seeds 1001-1011 (`archive/mag/data/mag1_compare_S5.txt`, was `results_mag1/mag1_compare_S5.txt`) and 153.0 ± 11.6
on 12 seeds (`results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt`); the six later seeds 1013-1023 average 160.8
against 145.4 for the first six (means computed here from the per-seed values in that file), a gap that was not
explained. **It failed as a test of MAGNET**: the field was not what chose the actions. The learned correction dug a
well of about 6-7 on *home* for free agents (whose true value is 0) and turned known resources into hills; the residual
term was 3-8 times larger than the field term and overrode it, so the action followed the field only 15 % of the time
when the job was home and 58 % when it was a resource (`archive/mag/data/mag1_field_20261214/README.md`, was
`r_evals/mag1_field_20261214/README.md`). Lesson: an unbounded learned correction plus a residual let the network
ignore the structure it was meant to test.

**Mag2 (2026-12-14).** Built to fix exactly that: no residual, the field in reward units (rule reward $R$ gated by a
learned $A = R\cdot 2\sigma(f_A)$, a learned continuation $W$, physical travel times, depletion by teammates' claims,
search sectors), and an action-equivariant Q-head that reads only field differences and the memory
(`dycon_mag2/README.md` in the live tree, package removed in the reorganisation). A rule-only "reality field" driven by
the true state had first shown that such a field can play well (189.2 ± 37.5 on 20 S5 scenarios, an upper reference
with full information; `archive/mag/data/field_reality_20261214/README.md`, was
`r_evals/field_reality_20261214/README.md`). The learned version **collapsed**: S5 15.2 on 2 seeds, no resource
collected (`archive/mag/data/mag2_compare_S5.txt`, was `results_mag2/mag2_compare_S5.txt`). The gates and $W$ went to
zero, the field became flat, every action got the same Q, the argmax tie picked "no force" 99.9 % of the time, and
agents that never move never see a resource: a self-consistent fixed point
(`archive/mag/data/mag2_field_20261214/diag/README.md`, was `r_evals/mag2_field_20261214/diag/README.md`). A 200k-step
probe with the intent loss off did not collapse (at 200k steps: field spread 0.15, $W$ 1.22, no "no force" actions;
`archive/mag/data/mag2_field_20261214/diag/timeline_noint.jsonl`, was `r_evals/.../diag/timeline_noint.jsonl`, against
spread 0.0 and $W$ 0.0004 in the failed run's `timeline_1001.jsonl` at 3 M steps), which points at $\mathcal L_{int}$
pushing the own row towards home, the target most often reached. This is a 1-seed, 200k-step diagnosis, not a
performance result. Mag2 was put on standby (user, 2026-12-15).

**Mag3 (2026-12-16/17).** The action came **only** from a learned field: a stock Q-head over field features alone (no
$h$), learned ingredients each with a hindsight calibration label (presence, arrival time, depletion), a gate floor so a
rewarded option cannot go to zero, a max-backup TD for the field, the learned map merge, and **no intent loss**
(`dycon_mag3/agent.py:1-24` in the live tree, package removed). The user's bar for stage 1 (3 seeds) was a field
correlation with the reality field of at least 0.8 and S5 at least 134.1. It reached 0.40 and 77.6 ± 32.8 (per seed
88.4 / 103.6 / 40.7) and was stopped (`archive/mag/data/mag3_field_20261217/decision.json`, was
`r_evals/mag3_field_20261217/decision.json`; `archive/mag/data/mag3_compare_S5.txt`, was
`results_mag3/mag3_compare_S5.txt`). The field's option values for free agents were biased low by about 23-31 reward
units, and the action matched the field's best 3-step move only 40-60 % of the time (seeds 1001 and 1003,
`archive/mag/data/mag3_field_20261217/metrics.json`, was `r_evals/mag3_field_20261217/metrics.json`). Lesson, shared with
Mag2: when the field is the only route to the action, any bias in it is paid in full, and the learned ingredients did
not become accurate enough.

**Umbra1 (UMBRA-lite V0, 2026-12-11; Research log §20, `docs/UMBRA_IMPLEMENTATION.md` §17).** Agents agreed on a
**price per contested entity** instead of an assignment. A student network proposed prices that K = 3 radio rounds
averaged with equal weights; each agent picked the target with the best utility $Q_i(e) - \lambda_i(e)$ among 12
candidates, a one-round claim protocol settled clashes, and a scripted navigator turned the target into a force. In
training a hindsight assignment LP on the true state gave dual prices, which a centralised teacher fitted and the
student distilled. The result was the worst of the project: S5 23.5 ± 10.3 on 6 seeds against v4's 134.1 (p < 0.0001),
4.4 resources collected per episode against 20.5. Every seed peaked at 7.9-28.2 on Val between 0.2 and 0.6 M steps and
then **unlearned**, ending between −9.5 and −0.1 at 7.5 M steps; the decline starts while the teacher still provides
most prices, so the hand-over alone does not explain it, and the cause was never diagnosed (`docs/UMBRA_IMPLEMENTATION.md`
§17.2). A numerical check also showed that one claim round does not give the assignment quality the design's
Theorem 2 promised (7 of 60 synthetic instances below the bound, `docs/UMBRA_IMPLEMENTATION.md` §17.1). Aborted by the user on 2026-12-15, code and
results deleted on 2026-12-16 (commit `87f2a4b` still holds the code).

**What the four have in common.** Each made a larger part of the decision learned and took away a fixed structure
that v4 had (the job set and the matching). None reached v4.2. v4.2 and v4.3 go the other way: they keep v4's fixed
job layer and change only how the jobs are agreed on, and v4.3 makes even that fixed.

---

### 4.9 Side by side

**What is learned and what is fixed.**

| | A-QMIX | COPA | v4 | v4.2 | v4.3 |
|---|---|---|---|---|---|
| Who decides an agent's job | — (no jobs) | the coach's $z_i$ | argmax of the own row of the averaged plan | the most certain fresh-enough claim, then the learned response | the maximum of the round-0 claims under the fixed order (freshest, then most certain, then priority) |
| Learned in the coordination layer | — | coach, VI posterior | scorer, $f_{loc}$, attention weights | $\pi_{self}$, $\pi_{pred}$, $\Delta_{self}$ | $\pi_{self}$, $\pi_{pred}$ |
| Fixed in the coordination layer | — | broadcast every 4 steps | map, jobs, availability, decoding, α, ε, expiry | map, jobs, availability, decoding, fusion rule, round roles | map, jobs, availability, decoding, total order, all rounds |
| Agreement | none | imposed | approximate (averaging) | not guaranteed | proven for $D \le 3$, no loss after round 0, no delay |
| TD gradient into the coordination layer | — | yes (through $z$ and the mixer) | yes, through all rounds | no (claims are discrete, messages detached) | no |
| Teammates' intentions in the critic | no | no | no | yes (ctx) | yes (ctx) |
| Coordination losses | — | $\mathcal L_{VI}$, entropy | $\mathcal L_{acc}$, $\mathcal L_{MI}$, $\mathcal L_{coh}$, $\mathcal L_{job}$ | $\mathcal L_{job}$, $\mathcal L_{pred}$, $\mathcal L_{int}$ | the same, $\mathcal L_{job}$ on round 0 only |

**Cost.** Parameters of the agent network (mixer and posteriors separate); bytes per step on S5 or by formula for 5
agents.

| | A-QMIX | COPA | v4 | v4.2 | v4.3 |
|---|---|---|---|---|---|
| Agent parameters | 383 006 | 399 390 (+ coach 249 600, VI 283 289) | 448 655 (+ posterior 349 957) | 551 674 (58 758 unused) | 512 377 (58 758 unused) |
| Mixer parameters | 998 400 | 132 096 | 998 400 | 998 400 | 998 400 |
| Radio | 0 | ≈ 658 B/step downlink, ideal channel | 4560 B/step (formula), 4524 measured | 67-72 numbers per message; 4573 B/step by v4's formula | as v4.2 |
| Training time per seed | 4.1 h (6 in parallel) | 2.4 h (3 in parallel) | 5.6 h (5 in parallel) | 4.6-4.7 h (2 in parallel) | not measured |
| Host RAM per training | — | — | ≈ 10 GB | ≈ 11.3 GB | not measured |

Sources: `docs/ALGORITHMS.md` §3, §5, §7.2, §8; Research log §13, §23.1-§23.5; v4.2 and v4.3 parameter counts computed
for this report (§4.5). Training times depend on how many runs share the GPU, so they are not a clean comparison
(Research log §23.5).

**Where each method stands** (orientation only; the analysis is in Part 5). S5, 12 seeds each, all seeds kept, Welch
against v4 (`+v4A_std`), from `results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt` (was
`results_v42/v42_12_compare_S5.txt`):

| Rank | Method (run) | S5 reward | vs v4 |
|---|---|---|---|
| 1 | COPA (`+COPA_std`) | 164.9 ± 14.6 | +30.8 (p < 0.001) |
| 2 | Mag1 (`+mag1A`) | 153.0 ± 11.6 | +19.0 (p = 0.002) |
| 3 | v4.2 (`+v42A`) | 144.6 ± 10.2 | +10.6 (p = 0.054; paired p = 0.023) |
| 4 | v5 FL (`+v5A_fl`) | 140.2 ± 15.4 | +6.1 (p = 0.332) |
| 5 | v4 (`+v4A_std`) | 134.1 ± 14.7 | — |
| 6 | A-QMIX + memory + map + radio (`+AQMIX_memComm`) | 125.3 ± 6.7 | −8.8 (p = 0.079) |
| 7 | A-QMIX (`+AQMIX_std`) | 113.0 ± 13.0 | −21.1 (p = 0.001) |
| — | v4.3 (`tr_A_v43`), v4.4 | 6 seeds only, not comparable with this table: 139.6 and 128 against v4.2's 150.7 on the same seeds (Part 6.15) | — |

The paired p for v4.2 is from `results/2026-12-16_v42-seeds12/data/v42_12_vs_v4_paired.txt`. Mag1's rank is a reward,
not a validation of its design (§4.8).

---

### 4.10 DyCon v4.4: agents share observations, not maps (added 2026-12-23)

**What it does.** v4.4 keeps the claims and the consensus of v4.3 (`rule` arm) or v4.2 (`learned` arm) and changes what agents
know and tell each other (user, 2026-12-19; design and decisions D1-D19 in `docs/DYCON44_PLAN.md`):
1. **Own map.** As in v4: 8 slots, fixed lifetimes (resource 60 steps, invader 30, "gone" 10), the invader model, own sightings
   (`tasks.observe`, `dycon4/tasks.py:116`).
2. **Observation round.** The first radio round of each step carries only what the sender sees in this step, with its position,
   held colour and `c`. The receiver writes it into its own map as if it had seen it itself, at the age of the message delay
   (`observe_reported`, `dycon44/agent.py`). A fact as new as or newer than the report stays. No map is sent, merged or
   relayed, and nothing in this step is learned.
3. **One encoder for map and observation.** The landmark tokens of the encoder are the map entries (position, type, present,
   age); an object in view is an entry of age 0. The claims come from this encoding.
4. **Claims and consensus.** Three claim rounds, as in the base version. Claim messages carry no landmarks.

**What is learned.** The same modules as in the base version. The only new weights are two inputs of the landmark tokens
(present, age): 512 633 parameters for `rule` (v4.3: 512 377), 551 930 for `learned` (v4.2: 551 674).

**Why test it.** `noMap` (Part 6.10) suggests that shared landmark information carries v4.2's gain. v4.4 asks how much of it survives
when agents pass on only what they see now, and whether claims computed from map and observation together are better.

**Limits.**
- Information travels one hop: what a teammate remembers, or what a third agent saw, never reaches me.
- v4.4 uses 4 radio rounds per step (v4.2, v4.3: 3), so it has one more chance per step to hear a teammate under packet loss.
- Two things change at once against v4.2 / v4.3, the messages and the encoder input. A difference cannot be assigned to one of
  them without a further arm.
- Mode A only; one invader slot.

**Result (2026-12-27).** Both arms are clearly worse than v4.2 on the same 6 seeds, lower on every seed, also after a Holm
correction for the 10 arms of the chain (p < 0.001):

| Rank | Run | Reward | Paired vs `tr_A_v42` | 95 % interval |
|---|---|---|---|---|
| 1 | `tr_A_v42` | 150.7 ± 6.0 | | |
| 2 | `tr_A_v44_rule` | 128.4 ± 2.8 | −22.3 (sd 4.9) | [−27.5, −17.2] |
| 3 | `tr_A_v44_learned` | 127.7 ± 3.4 | −23.0 (sd 4.3) | [−27.6, −18.5] |

- **The kind of consensus does not matter here:** learned − rule = −0.7 (sd 1.3, p = 0.23).
- **The maps are worse than with map sharing, but better than without any sharing.** Share of the existing objects an agent
  knows: v4.2 28 %, v4.4 21 to 22 %, v4.2 `noMap` 10 %. Mean position error: 0.06, 0.17, 0.24
  (`ablations/v4.4/_tables/data/map_quality.txt`, 30 S5 episodes per seed).
- **Map quality alone does not explain the loss.** `noMap` has poorer maps and still scores 138.1, about 10 above v4.4
  (v4.4 learned − `noMap` = −10.4, p = 0.056). The other change is the encoder input. The two are not separated; that needs v4.2 with
  map sharing and only the new encoder. Not scheduled.
- By decision D19 v4.4 gets no 12-seed run, because it is significantly worse than v4.2.

---

## Part 5. Results

This part collects every headline comparison of the project in one place, as tier lists: best reward first, with a
rank, mean ± std over seeds, the number of seeds, and the difference and p-value against a named reference with
the test named. It covers the 12-seed main runs, radius 0.2 L, mode B, the generalisation sets (team size and
several invaders), test-time robustness, and the homogeneity of the agents' targets. Archived and failed methods
are listed once, for the record (§5.9). The ablations, which take one method and switch one piece off, are in
Part 6; Part 5 cites an ablation only where a headline reading depends on it.

Conventions:
- Result files are cited as the preface ("How to read this report") explains: new layout first, old path in
  parentheses; a file with neither a dry-run entry nor a rule is cited by its old path only, and this is said.
- Every number is copied from the file cited next to it. Counts ("8 of 12 seeds") and ranges ("0.26–0.35") are read
  off the per-seed lists in the same files; no new statistics are computed in this part.
- The older text this part consolidates is kept verbatim in Appendix A: Research log §9.2, §12, §15, §16.2, §22, §23.2–§23.4.
- v4.3 and v4.4 were trained after this part was written; their results are in Part 6.15 and Part 4.10. Every DyCon number in this
  part is v4, v4.2 or an archived version.
  v4.3's fusion order was changed on 2026-12-18 to **freshness first**, key `(-age, p, claimant priority, claimant
  index, job)` (`dycon43/consensus.py:5-15`, `order_keys` at `:40-43`); no number in this part depends on it.
- Arm names of 2026-12-18: `tr_A_v42_noMap` is the campaign arm **without map sharing** (`v4.share_map: false`; config
  `dycon42/config/v42_noMap.yaml` in the live tree), done. The arm without map **memory** (map lifetimes 0)
  is called `noMapMem` on this branch (`dycon42/config/v42_noMapMem.yaml`) (done, −6.2, n.s., Part 6.15). Neither has a
  result yet (§5.11, caveat 10). The planned arms on v4.2's learned layers are in `docs/ABLATION_PLAN_LEARNING_LAYERS.md`.
- **Update, 2026-12-18, 20:12 JST.** `tr_A_v42_noMap` finished at 18:59 JST and now has a result: 138.1 ± 10.4 against
  v4.2's 150.7 on the same 6 seeds, paired −12.6 (sd 14.0, p = 0.077), Welch −12.6 (p = 0.033) (`ablations/v4.2/noMap/data/v42_noMap_paired.txt` (by rule; was `results_v42/v42_noMap_paired.txt`)
  and `v42_noMap_compare_S5.txt`; Part 6.10). `noMapMem` still has no result. `tr_A_v42_K5` trains since 19:00 JST.
- Files written after the dry run (the 2026-12-17 campaign arms after `noCons`) get their new path from the script's
  rules, as `docs/ABLATION_PLAN_LEARNING_LAYERS.md` explains (`reorganize_20261217.py:76` and `:135-143`): loose
  `results_v42/v42_<arm>_*` files and `tr_A_v42_<arm>` folders go to `ablations/v4.2/<arm>/data/`. Such paths are
  marked "(by rule)".

### 5.1 How to read the numbers

**Protocol** (Part 3.14; Research log §11).
- Test set **S5**: teams of 5 agents, characteristics from the unseen test ranges, 1 invader, **1000 stored
  scenarios per seed**, greedy policy (ε = 0).
- Checkpoint: each seed's **best on validation** (`val35`, 200 episodes, checked every 100k steps), "best_val".
  Validation and test scenarios are different sets, so choosing the checkpoint on Val does not bias the S5 number.
- Reward = the team's episode reward (metric M1), averaged over the 1000 scenarios, giving one number per seed.
- **mean ± std is over the seed means** (sample std). The per-seed standard error over 1000 episodes is about 1
  reward point, while seeds differ by 3 to 15 points (Research log §11). **The number of seeds limits every
  comparison in this part**, not the number of episodes.

**Tests.**
- **Welch's t-test** on the seed means of two runs (`dycon4/compare.py:71`, `dycon4/final_report.py:115`:
  `scipy.stats.ttest_ind(..., equal_var=False)`). It does not assume equal variances or equal seed counts. This is
  the default in every table below.
- **Paired t-test** over the seeds both runs have (`dycon42/paired.py:27-35`: `scipy.stats.ttest_rel`). It removes
  the seed-to-seed variation that is shared by the two runs, so it is more sensitive. Its assumption is that a seed
  number affects both methods the same way (same initialisation stream, same training-scenario stream); this
  assumption was checked on 2026-12-27 and does not hold: the median correlation between two runs over the seeds is 0.02, so
  pairing gains almost nothing. Where both tests exist, both are given.
- **Threshold.** p < 0.05 is marked significant. The final report (`results/2026-12-13_final_compare/data/FINDINGS.txt`,
  was `r_evals/final_compare_20261213/FINDINGS.txt`) makes about 41 comparisons **without a multiple-comparison
  correction** and says to "treat 0.01 < p < 0.05 as suggestive". This part follows that rule: p < 0.01 is
  **solid**, 0.01 ≤ p < 0.05 is **suggestive**, p ≥ 0.05 is **not significant**.
- A p-value ≥ 0.05 means the seeds cannot separate the two runs, not that they are equal.

**Outlier rule** (`dycon4/outliers.py:1-32`; user rule of 2026-12-02, fixed before the 12-seed runs were trained).
- For every run, the k seeds farthest from the run's median S5 reward are removed: k = 2 of 12, k = 1 of 6.
  Removed seeds can be high or low. The removed seeds are recorded in `dycon4/config/excluded_seeds.yaml`.
- Every table states whether it is "all seeds" or "trimmed". In the results up to 2026-12-27 the all-seeds table is the main
  one (Research log §15) and the trimmed table is a sensitivity check. **From the v4.5 / v4.6 campaign on, the main tables use
  10 of 12 seeds** (user, 2027-01-01). The all-seeds tables are saved next to them, and a verdict that changes is reported.
- The rule is symmetric for one run, but not for a comparison: it can remove the worst seeds of one run and the
  best seeds of the other. The clearest case is `+v4A_noCons` against `+v4A_std` (§5.2, reading 5).

**Which seeds a run has.**
- The `+` runs have 12 seeds, 1001 to 1023 (odd). Their first seeds are **copies of earlier 5- or 6-seed runs**,
  not new trainings (Research log §15). The per-seed numbers show this directly
  (`results/2026-12-06_seeds12/data/seeds12_compare_S5.txt`, was `results_v4/seeds12_compare_S5.txt`;
  `ablations/A-QMIX/_tables/data/fair_compare_S5.txt`, was `results_v4/fair_compare_S5.txt`):
  - `tr_A_v4` (5 seeds) = seeds 1001–1009 of `+v4A_std` (143.4, 123.1, 151.3, 150.4, 144.4 in both);
  - `tr_A_v4_eps0` = seeds 1001–1009 of `+v4A_noCons`;
  - `tr_AQMIX1` (10 seeds) = seeds 1001–1019 of `+AQMIX_std`;
  - `tr_COPA2` (5 seeds) = seeds 1001–1009 of `+COPA_std`;
  - `tr_A_v42` (6 seeds) = seeds 1001–1011 of `+v42A` (`results/2026-12-16_v42-seeds12/data/v42_12_vs_v4_paired.txt`,
    was `results_v42/v42_12_vs_v4_paired.txt`);
  - `tr_AQ_comm` (5 seeds) = seeds 1001–1009 of `+AQMIX_memComm` (113.1, 122.7, 134.0, 129.0, 120.3 in both;
    `fair_compare_S5.txt` and `v42_12_compare_S5.txt`);
  - `tr_AQF1` (3 seeds) = seeds 1001–1005 of `tr_AQF2`, and `tr_COPA1` (3 seeds) = seeds 1001–1005 of `tr_COPA2`
    (`fair_compare_S5.txt`).
  So a 5- or 6-seed table and a 12-seed table of the same method are **not independent evidence**.
- The DyCon learner is not bitwise deterministic on the GPU (the stock COPA code is), so a retrained seed would not
  reproduce its number exactly (Research log §15).

**Run names used in this part.**

| Run | Method | What it is |
|---|---|---|
| `+COPA_std` | COPA | coach-player baseline; the coach sees the whole state every 4 steps |
| `+v42A` (`tr_A_v42` = its first 6 seeds) | DyCon v4.2 | v4's jobs and map; belief-row claims fused by maximum certainty; teammates' intentions in the critic |
| `+v4A_std` (`tr_A_v4` = its first 5 seeds) | DyCon v4 | explicit jobs, rule-based map, consensus by averaging plan logits; **the reference** |
| `+v4A_obs02`, `tr_A_v42_obs02` | v4, v4.2 | the same, observation radius 0.2 L instead of 0.1 L |
| `+v4B_std` | DyCon v4, mode B | onboard 120° cone with noise and delay instead of the disc |
| `+v4A_noCons` | v4 without consensus | trained with ε = 0 and no `L_acc`: plan copies never averaged |
| `+AQMIX_memComm` | A-QMIX + memory + map + radio | v4's information (memory, map, messages) without the plan and the consensus |
| `+AQMIX_std` | A-QMIX | independent agents, own view only, no communication |
| `tr_AQF2` | A-QMIX-full | every agent sees every entity: an observability oracle, 5 seeds |
| `+v5A_fl`, `tr_A_v5_eb` | DyCon v5 (archived) | task-agnostic job layer, fully latent (FL) or entity-based (EB) |
| `+mag1A` (`tr_A_mag1` = its first 6 seeds) | DyCon_Mag1 (archived) | MAGNET potential field over the v5 EB claim matrix |

All runs are mode A at radius 0.1 L (0.65 m) unless the table says otherwise.

### 5.2 The main comparison: 12 seeds, radius 0.1 L, mode A

**All seeds (main result).** Welch against `+v4A_std`. Sources: `results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt`
(was `results_v42/v42_12_compare_S5.txt`), "All seeds (no removal)"; `+v4A_obs02` from
`ablations/v4.2/obs02/data/v42_obs02_compare_S5.txt` (was `results_v42/v42_obs02_compare_S5.txt`), "All seeds";
`+v4A_noCons` from `ablations/v4/auxQ/data/auxq_compare_S5.txt` (was `results_v4/auxq_compare_S5.txt`), "All seeds";
both agree with `results/2026-12-13_final_compare/data/FINDINGS.txt` (items 6 and 35). (`seeds12_compare_S5.txt`
holds only the trimmed tables.) `+v4B_std` from `ablations/v4/_tables/data/v4abl_compare_S5.txt` (was
`results_v4/v4abl_compare_S5.txt`).
Rows marked *setting* differ from the reference in radius or sensor, and rows marked *archived* are methods no longer
developed (§5.9); they are kept in the ranking so that nothing is hidden.

| Rank | Run | Method | n | Reward | Caught | Breaches | Collected | Delivered | vs v4 (Welch p) | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `+COPA_std` | COPA | 12 | 164.9 ± 14.6 | 5.5 | 0.9 | 19.9 | 17.9 | +30.8 (< 0.001) | solid |
| 2 | `+v4A_obs02` | v4, *setting*: radius 0.2 L | 12 | 154.8 ± 3.2 | 6.2 | 0.5 | 22.3 | 20.2 | +20.7 (< 0.001) | solid |
| 3 | `+mag1A` | Mag1, *archived* | 12 | 153.0 ± 11.6 | 4.7 | 1.5 | 21.0 | 19.0 | +19.0 (0.002) | solid, but see the batch caveat (§5.11) |
| 4 | `+v42A` | **v4.2** | 12 | **144.6 ± 10.2** | 5.0 | 1.3 | 22.1 | 20.1 | +10.6 (0.054); **paired p = 0.023** | suggestive (paired only) |
| 5 | `+v5A_fl` | v5 FL, *archived* | 12 | 140.2 ± 15.4 | 4.9 | 1.4 | 21.4 | 19.5 | +6.1 (0.332) | not significant |
| 6 | `+v4A_std` | **v4 (reference)** | 12 | **134.1 ± 14.7** | 4.6 | 1.5 | 20.5 | 18.6 | — | — |
| 7 | `+v4A_noCons` | v4 without consensus | 12 | 130.0 ± 11.2 | 4.2 | 1.8 | 19.6 | 17.8 | −4.1 (0.453) | not significant |
| 8 | `+AQMIX_memComm` | A-QMIX + memory + map + radio | 12 | 125.3 ± 6.7 | 4.3 | 1.8 | 17.0 | 15.4 | −8.8 (0.079) | not significant |
| 9 | `+v4B_std` | v4, *setting*: mode B | 12 | 116.9 ± 3.0 | 3.3 | 2.5 | 19.2 | 17.4 | −17.1 (0.002) | solid |
| 10 | `+AQMIX_std` | A-QMIX | 12 | 113.0 ± 13.0 | 4.0 | 2.0 | 16.0 | 14.5 | −21.1 (0.001) | solid |

Caught, breaches, collected and delivered are per episode, mean over seeds. "Breaches" = invaders that reached home.

**Oracle reference, not in the ranking** (only 5 seeds): A-QMIX-full `tr_AQF2`, 148.5 ± 31.8, seeds 172.5 / 154.4 /
136.5 / 179.1 / 100.0. Against `tr_A_v4` on the same 5 seeds: +5.9 (Welch p = 0.711)
(`ablations/A-QMIX/_tables/data/fair_compare_S5.txt`, was `results_v4/fair_compare_S5.txt`). Its spread comes from one
weak seed (1009, 100.0).

**5-seed reference table: what full observation and the radio are worth** (all seeds kept except one, see the
last column; Welch against `tr_A_v4`; same file, "vs DyCon v4 (tr_A_v4)"). These runs were trained on 5 seeds
(1001–1009) only, so they sit beside the 12-seed table rather than in it. The arm-by-arm reading (what memory, the
own map and the radio add to A-QMIX) is Part 6.8; here the table answers one headline question: **how far is v4
from a team that sees everything?** The duplicates `tr_COPA1` and `tr_AQF1` (§5.1) are left out. So is `tr_AQMIX2`
(5 seeds, 111.3 ± 12.2, −31.2, p = 0.003): its per-seed values are those of seeds 1001–1009 of `tr_AQMIX1`
(129.4, 117.6, 99.2, 106.1, 104.2 in both, `fair_compare_S5.txt`), so it is a duplicate too.

| Rank | Run | What it sees / hears | n | Reward | vs `tr_A_v4` (Welch p) | Note |
|---|---|---|---|---|---|---|
| 1 | `tr_AQF_mem` | every entity; memory and own map; no radio | 4 | 177.8 ± 7.3 | +35.3 (0.001) | seed 1003 (29.6, collapsed) excluded by user decision 2026-11-30 |
| 2 | `tr_AQF_comm` | every entity; memory, map and radio | 5 | 166.5 ± 15.3 | +24.0 (0.025) | |
| 3 | `tr_COPA2` | coach with the global state every 4 steps | 5 | 162.7 ± 14.4 | +20.2 (0.041) | = first 5 seeds of `+COPA_std` |
| 4 | `tr_AQF2` | every entity; no memory, no radio | 5 | 148.5 ± 31.8 | +5.9 (0.711) | one weak seed (100.0) |
| 5 | `tr_A_v4` | **DyCon v4 (reference)** | 5 | **142.5 ± 11.4** | — | = first 5 seeds of `+v4A_std` |
| 6 | `tr_A_v4_K0` | v4 trained without messages | 5 | 133.0 ± 12.3 | −9.6 (0.240) | Part 6.2 |
| 7 | `tr_A_v4_eps0` | v4 trained without averaging | 5 | 128.6 ± 13.2 | −13.9 (0.113) | = first 5 seeds of `+v4A_noCons` |
| 8 | `tr_AQ_comm` | own view; memory, map and radio | 5 | 123.8 ± 8.0 | −18.7 (0.019) | = first 5 seeds of `+AQMIX_memComm` |
| 9 | `tr_AQ_mem` | own view; memory and own map | 5 | 122.9 ± 22.5 | −19.6 (0.133) | |
| 10 | `tr_AQMIX1` | own view only | 10 | 113.8 ± 14.0 | −28.8 (0.002) | = first 10 seeds of `+AQMIX_std` |
| 11 | `tr_AQ_gru` | own view; carried memory (GRU), DyCon learner | 5 | 109.1 ± 5.1 | −33.4 (0.001) | Part 6.8 |

**Reading.** Seeing every entity *and* remembering it (`tr_AQF_mem`) is the best arm of the project, 35 points above
v4 and above COPA's 162.7 (that pair is not tested in any file). Full observation without memory (`tr_AQF2`) is only
+5.9 above v4 and very unstable. So the ceiling for this task is set by **what the team knows over time**, not by how
the agents agree; v4 (142.5) sits between `tr_AQMIX1` (113.8) and `tr_AQF_mem` (177.8), reaching part of the way with
a partial view plus radio, map and plan. These are 5-seed numbers with stds of 7 to 32, so the ranks inside the top four are not firm.

**Trimmed (2 of 12 seeds removed per run), with the defence success rate.** Welch against `+v4A_std`. Sources:
`results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt` (was `results_v42/v42_12_compare_S5.txt`), "Outliers removed";
`results/2026-12-06_seeds12/data/seeds12_compare_S5.txt`; `ablations/v4/_tables/data/v4abl_compare_S5.txt`. Defence
success (share of invaders stopped before home) from `results/2026-12-16_v42_report/data/04_all_runs_ranked_S5.txt` and
`02_tasks_table_v42_vs_baselines_v4.md` in the same folder (was `r_evals/v42_report_20261216/`); "–" = that file leaves
the run out.

| Rank | Run | n | Reward | Defence success | Collected | Delivered | vs v4 (Welch p) | Seeds removed (reward) |
|---|---|---|---|---|---|---|---|---|
| 1 | `+COPA_std` | 10 | 169.4 ± 10.7 | 86.2 % | 20.2 | 18.2 | +31.1 (< 0.001) | 1009 (150.5), 1011 (134.5) |
| 2 | `+mag1A` (archived) | 10 | 156.5 ± 9.2 | – | 21.4 | 19.4 | +18.2 (0.001) | 1001 (136.0), 1005 (136.0) |
| 3 | `+v4A_obs02` (0.2 L) | 10 | 155.7 ± 2.6 | 92.3 % | 22.4 | 20.3 | +17.5 (0.001) | 1009 (149.2), 1015 (151.4) |
| 4 | `+v42A` | 10 | **147.9 ± 7.5** | 79.6 % | 22.5 | 20.5 | +9.6 (0.049) | 1013 (129.8), 1021 (127.2) |
| 5 | `+v5A_fl` (archived) | 10 | 145.1 ± 11.1 | – | 22.1 | 20.0 | +6.8 (0.205) | 1005 (121.7), 1011 (109.7) |
| 6 | `+v4A_std` | 10 | **138.3 ± 12.0** | 75.2 % | 21.0 | 19.1 | — | 1013 (114.7), 1023 (111.5) |
| 7 | `+AQMIX_memComm` | 10 | 127.5 ± 4.7 | – | 17.4 | 15.8 | −10.8 (0.022) | 1001 (113.1), 1013 (115.7) |
| 8 | `+v4A_noCons` | 10 | 126.2 ± 7.6 | 66.8 % | 19.0 | 17.2 | −12.1 (0.017) | 1007 (151.3), 1013 (146.7) |
| 9 | `+v4B_std` (mode B) | 10 | 118.0 ± 1.6 | 56.1 % | 19.4 | 17.6 | −20.3 (< 0.001) | 1005 (109.3), 1007 (114.1) |
| 10 | `+AQMIX_std` | 10 | 108.3 ± 7.0 | 63.5 % | 15.7 | 14.1 | −30.0 (< 0.001) | 1001 (129.4), 1019 (143.2) |

**Same 6 seeds (1001–1011), all kept.** Welch against `+v4A_std` on these seeds. Sources:
`ablations/v4.2/_reference/data/v42_compare_S5.txt` (was `results_v42/v42_compare_S5.txt`), "Same seeds";
`ablations/v4.2/obs02/data/v42_obs02_compare_S5.txt` (was `results_v42/v42_obs02_compare_S5.txt`) for the radius-0.2 rows;
`ablations/v4/_tables/data/v4abl_compare_S5.txt` for mode B; `ablations/v4/auxQ/data/auxq_compare_S5.txt`
(was `results_v4/auxq_compare_S5.txt`) for `+v4A_noCons`; `archive/v5/data/v5_compare_S5.txt` (was `results_v5/v5_compare_S5.txt`)
for v5 EB.

| Rank | Run | n | Reward | vs v4 (Welch p) | Verdict |
|---|---|---|---|---|---|
| 1 | `+COPA_std` | 6 | 158.0 ± 17.3 | +14.8 (0.108) | not significant |
| 2 | `tr_A_v42_obs02` (0.2 L) | 6 | 155.8 ± 3.4 | +12.5 (0.030) | suggestive |
| 3 | `+v4A_obs02` (0.2 L) | 6 | 155.3 ± 3.9 | +12.1 (0.035) | suggestive |
| 4 | `tr_A_v42` | 6 | **150.7 ± 6.0** | +7.5 (0.162); paired p = 0.230 | not significant |
| 5 | `+mag1A` (archived) | 6 | 145.3 ± 11.8 | +2.1 (0.748) | not significant |
| 6 | `+v4A_std` | 6 | **143.2 ± 10.3** | — | — |
| 7 | `+v5A_fl` (archived) | 6 | 138.4 ± 20.8 | −4.8 (0.628) | not significant |
| 8 | `tr_A_v5_eb` (archived) | 6 | 135.1 ± 10.3 | −8.1 (0.201) | not significant |
| 9 | `+v4A_noCons` | 6 | 130.1 ± 12.3 | −13.1 (0.075) | not significant |
| 10 | `+AQMIX_memComm` | 6 | 124.0 ± 7.2 | −19.2 (0.005) | solid |
| 11 | `+v4B_std` (mode B) | 6 | 115.7 ± 3.7 | −27.5 (0.001) | solid |
| 12 | `+AQMIX_std` | 6 | 109.2 ± 12.0 | −34.0 (< 0.001) | solid |

**Reading.**
1. **COPA is the best method at radius 0.1 L, by a wide margin, and this is solid** (+30.8, p < 0.001 against v4;
   −20.3, p = 0.001 for v4.2 against COPA, `v42_12_compare_S5.txt`, "All seeds, Welch vs +COPA_std"). Why: COPA's
   coach sees the whole state, so it is an information advantage, not a better learner. The task numbers say where
   it shows. COPA lets fewer invaders reach home (0.9 against 1.3 for v4.2 and 1.5 for v4) but **collects fewer
   resources than v4.2** (19.9 against 22.1). Its remaining advantage is mostly in how much each pick-up pays: on 12 seeds,
   COPA's mean skill per pick-up is 0.645 against 0.504 for v4 and 0.497 for v4.2 (chance is 0.497). In reward points, COPA
   minus v4.2 is +18.7 from pick-ups, −2.2 from deliveries and +3.8 from defence. Part of this is not information about the
   world: A-QMIX without a radio reaches 0.563, because its agents see their own skills and DyCon's do not (Part 7.3.8).
   **Training was still improving at 7.5 M steps** for every method: from 6.0-6.5 M to 7.0-7.5 M steps the validation reward rises by
   6.3 (v4), 5.5 (v4.2), 4.7 (`+AQMIX_memComm`) and 4.6 (COPA). The budget is equal for all, so the ranking is fair at 7.5 M; it
   is not a statement about converged training.
2. **Seeing more is the largest single lever, and it also makes training reliable.** v4 at radius 0.2 L is +20.7
   (p < 0.001) above v4 at 0.1 L, and its seed std is 3.2 against 14.7. More in §5.4.
3. **v4 beats A-QMIX solidly** (+21.1, p = 0.001), and it beats it in every task column: more caught, fewer
   breaches, more collected and delivered. This is the whole DyCon package (map, radio, memory, plan, consensus)
   against independent agents (FINDINGS item 7).
4. **v4 against the same information without the plan and consensus (`+AQMIX_memComm`) is borderline**:
   +8.8 with p = 0.079 on all seeds, +10.8 with p = 0.022 trimmed, +19.2 with p = 0.005 on the first 6 seeds. The
   gap is in harvesting (collected 20.5 against 17.0), not in defence (caught 4.6 against 4.3). So the plan layer
   helps the team spread over resources; its defence gain is small.
5. **Consensus itself, in v4, is not established.** `+v4A_noCons` is −4.1 (p = 0.453) on all seeds but −12.1
   (p = 0.017) trimmed. The trimmed result is an artefact of the outlier rule: it removed v4's **two worst** seeds
   (1013: 114.7, 1023: 111.5) and the no-consensus run's **two best** (1007: 151.3, 1013: 146.7)
   (`results/2026-12-06_seeds12/data/seeds12_outliers.txt`, was `results_v4/seeds12_outliers.txt`). The all-seeds
   number is the honest one (Research log §15). Part 6.2 has the other consensus ablations.
6. **v4.2 against v4 is suggestive, not solid.** On the same 12 seeds the paired test gives +10.6 (p = 0.023);
   Welch on the same data gives p = 0.054; trimmed Welch gives +9.6 (p = 0.049); on the first 6 seeds alone the
   paired test gives +7.5 (p = 0.230). Every view points the same way, but no single p is below 0.01. §5.3 shows
   where the difference comes from.
7. **v4.2 does not beat COPA** in any view (−20.3, p = 0.001 on all seeds; −21.5, p < 0.001 trimmed,
   `02_tasks_table_v42_vs_baselines_v4.md`). It ties A-QMIX-full (148.5 against 147.9 trimmed, p = 0.968, same file),
   but A-QMIX-full has 5 seeds and one of them is weak.
8. **Why the three views give different means for the same method.** The first 6 seeds of v4 average 143.2; all 12
   average 134.1, because 4 of the 6 later seeds are weak (1013: 114.7, 1017: 122.8, 1021: 123.2, 1023: 111.5). The
   same seed number is not equally lucky for every method (COPA's seeds 1001–1011 average 158.0, all 12 average
   164.9). **Compare methods only on the same seeds or with the paired test**, never a 6-seed mean against a
   12-seed mean.

### 5.3 v4.2 against v4, seed by seed

Paired, all seeds kept (`results/2026-12-16_v42-seeds12/data/v42_12_vs_v4_paired.txt`, was
`results_v42/v42_12_vs_v4_paired.txt`). Seeds 1001–1011 are the original 6-seed runs; 1013–1023 were trained later.

| Seed | v4.2 | v4 | Difference |
|---|---|---|---|
| 1001 | 141.9 | 143.4 | −1.5 |
| 1003 | 154.5 | 123.1 | +31.3 |
| 1005 | 149.8 | 151.3 | −1.5 |
| 1007 | 146.6 | 150.4 | −3.8 |
| 1009 | 158.6 | 144.4 | +14.1 |
| 1011 | 153.1 | 146.6 | +6.5 |
| 1013 | 129.8 | 114.7 | +15.1 |
| 1015 | 144.2 | 147.4 | −3.1 |
| 1017 | 153.3 | 122.8 | +30.5 |
| 1019 | 133.0 | 130.0 | +3.1 |
| 1021 | 127.2 | 123.2 | +4.0 |
| 1023 | 143.7 | 111.5 | +32.2 |
| **Mean** | **144.6** | **134.1** | **+10.6** (sd 13.9, t = 2.63, p = 0.023, n = 12) |

**Reading.**
- v4.2 is ahead on 8 of 12 seeds. The 4 seeds where it is behind are all close (−1.5 to −3.8).
- **The gain is concentrated where v4 trained badly.** The three largest differences (+31.3, +30.5, +32.2) are the
  seeds where v4 scored 123.1, 122.8 and 111.5. Where v4 trained well (143–151), v4.2 is within a few points. Seeds of two
  runs are almost uncorrelated, so this pattern is expected from chance too and does not show that v4.2 repairs bad runs. What
  the data show: a higher mean, a lower seed std (10.2 against 14.7) and a median gain of +5.3, half of the mean gain. Its best
  seed (158.6) is also above v4's best (151.3).
- **How much weight it can carry.** v4.2 was developed on S5, the set of this table, and 6 seeds were added after a first look
  (+7.5, p = 0.23, then +13.6 on the new ones). Welch gives p = 0.054, Mann-Whitney 0.089, and a correction for the 8 versions
  tried would give about 0.18. The result is **suggestive**.
- **Where the reward comes from** (trimmed, 10 seeds each, `results/2026-12-16_v42_report/data/02_tasks_table_v42_vs_baselines_v4.md`):
  defence success 79.6 % against 75.2 %, invaders caught 5.1 against 4.7, reached home 1.2 against 1.5, resources
  collected 22.5 against 21.0, delivered 20.5 against 19.1. v4.2 is better on **every** task, and collects the most
  of every method in the table, COPA included (20.2).
- **Why it might be better** is not settled by these numbers. Research log §23.1 gives the two design reasons
  (exact per-agent agreement by max fusion; the teammates' intentions in the critic). The first is now in doubt:
  v4.2 trained **without any claim exchange** (`tr_A_v42_noCons`) scores 152.6 against 150.7 on the same 6 seeds,
  paired +1.9 (p = 0.698) (`ablations/v4.2/noCons/data/v42_noCons_paired.txt`, was `results_v42/v42_noCons_paired.txt`).
  The full analysis is Part 6.10.
- **The hand-coded map merge looks like the part that works, but this is not shown yet.** Replacing v4.2's
  freshest-wins map merge by a learned merge (`tr_A_v42_lmerge`) gives 144.5 ± 4.6 against 150.7 on the same 6
  seeds, paired −6.2 (sd 8.7, p = 0.139), lower on 5 of 6 seeds (`ablations/v4.2/lmerge/data/v42_lmerge_paired.txt`
  (by rule), was `results_v42/v42_lmerge_paired.txt`). Not significant. The direct test, v4.2 without map sharing
  (`tr_A_v42_noMap`), is training (§5.11, caveat 10). Update, 20:12 JST: it has finished. Without map sharing v4.2
  scores 138.1 against 150.7, paired −12.6 (sd 14.0, p = 0.077), lower on 5 of 6 seeds; Welch p = 0.033
  (`ablations/v4.2/noMap/data/v42_noMap_paired.txt` (by rule; was `results_v42/v42_noMap_paired.txt`), `v42_noMap_compare_S5.txt`). So the **shared map** (not its merge rule) looks like the part
  that carries v4.2's gain; suggestive, not significant by the paired test (Part 6.10).
- **Earlier v4.2 statements that the 12 seeds revised.** On 6 seeds v4.2 looked +16.7 above v4 (p = 0.004), but
  that compared v4.2's first 6 seeds with all 12 of v4's (Research log §23.2). On the same 6 seeds it is +7.5
  (paired p = 0.230). The later 6 seeds of v4.2 were also weaker than its first 6 (129.8 to 153.3 against 141.9
  to 158.6), so its 12-seed mean (144.6) is below its 6-seed mean (150.7).

### 5.4 Radius 0.2 L: when every agent sees more

**Same-radius tier list** (trimmed, Welch against v4.2 at 0.2 L;
`results/2026-12-16_v42_report/data/13_obs02_S5.txt`, was `r_evals/v42_report_20261216/13_obs02_S5.txt`):

| Rank | Method (radius 0.2 L) | Run | n | Reward | Defence success | vs v4.2 r0.2 (Welch p) |
|---|---|---|---|---|---|---|
| 1 | DyCon v4 | `+v4A_obs02` | 10 | 155.7 ± 2.6 | 92.3 % | +0.8 (0.609) |
| 2 | DyCon v4.2 | `tr_A_v42_obs02` | 5 | 154.9 ± 2.9 | 91.8 % | — |
| 3 | A-QMIX | `tr_AQMIX_obs02` | 3 | 149.4 ± 4.4 | 87.2 % | −5.5 (0.144) |
| 4 | COPA | `tr_COPA_obs02` | 3 | 146.4 ± 11.5 | 89.4 % | −8.5 (0.329) |

**All seeds and paired** (`ablations/v4.2/obs02/data/v42_obs02_compare_S5.txt` and `v42_obs02_paired.txt`, was
`results_v42/`; FINDINGS item 6):

| Comparison | Difference | Test | p | Verdict |
|---|---|---|---|---|
| v4 r0.2 (12 seeds, 154.8 ± 3.2) − v4 r0.1 (12 seeds, 134.1 ± 14.7) | +20.7 | Welch | < 0.001 | solid |
| v4.2 r0.2 (6, 155.8 ± 3.4) − v4 r0.2 (same 6, 155.3 ± 3.9) | +0.5 (sd 6.0) | paired | 0.853 | equal within the seeds |
| v4.2 r0.2 − v4.2 r0.1 (same 6 seeds) | +5.0 (sd 7.3) | paired | 0.153 | not significant |

**Reading.**
- **At 0.2 L the methods converge.** v4 and v4.2 are equal (p = 0.85), and A-QMIX without any communication
  reaches 149.4. At 0.1 L, A-QMIX is at 108.3 (trimmed, 10 seeds). The two A-QMIX numbers are not on the same
  seeds or seed count, so the size of the jump is indicative only; its direction is clear.
- **Why:** at 0.2 L the visible area is four times larger, so an agent sees most of what matters near it, and what
  the messages and the consensus would add is already in its own view. The DyCon advantage over A-QMIX and v4.2's
  advantage over v4 both live at the small radius, where the agents depend on each other's information (Research
  log §23.3). This matches the decision rule of Research log §14.3: the DyCon − A-QMIX gap **shrinks** with the
  radius, so DyCon mainly compensates for blindness.
- **Reliability.** Both DyCon versions have a seed std of about 3 at 0.2 L against 10–15 at 0.1 L. A larger view
  removes the bad seeds as well as raising the mean.
- **COPA does worse at 0.2 L than at 0.1 L on the same seeds.** COPA at 0.2 L scores 146.4 ± 11.5 on seeds 1001 /
  1005 / 1007; the same seeds at 0.1 L scored 164.3, 186.7 and 158.5 (`seeds12_compare_S5.txt`). This is 3 seeds,
  not tested, and not explained; it is listed as an open point (Part 7).
- **Several invaders at 0.2 L** (3 seeds each, S5_inv3, Welch against v4 r0.2;
  `results/2026-12-13_final_compare/data/multi_invaders/4_obs02_vs_baselines_S5_inv3/tier_list.txt`, was
  `r_evals/final_compare_20261213/multi_invaders/...`): v4 r0.2 183.2 ± 3.5; A-QMIX r0.2 172.8 ± 1.9 (−10.3,
  p = 0.019); COPA r0.2 171.5 ± 9.7 (−11.7, p = 0.161). With more to do, v4's lead over A-QMIX reappears even at 0.2 L.
- Larger radii (0.5 L and unlimited, 3 seeds) are ablations: Part 6.5. In brief, on seeds 1001 / 1005 / 1007 with
  Welch against v4 at 0.1 L (148.4 ± 4.3): 0.2 L 156.6 ± 1.3 (+8.3, p = 0.071), 0.5 L 144.2 ± 6.9 (−4.2, p = 0.431),
  unlimited 116.9 ± 19.3 (−31.4, p = 0.100) (`ablations/v4/_tables/data/obs_compare_S5.txt`, was
  `results_v4/obs_compare_S5.txt`). More view is **not** better without limit: with an unlimited view v4 trained
  worse and less reliably on these 3 seeds. The cause has not been measured; Part 6.5 has the per-radius tables,
  including several invaders.

### 5.5 Mode B: the onboard cone

Mode B replaces the 360° disc by a 120° cone of the same area (1.126 m), with detection probability, position noise
and a 1–2 step delay (Part 3.10). Only DyCon runs in mode B: COPA's encoder is mode A only (Research log §9.1).

**12 seeds, v4** (`ablations/v4/_tables/data/v4abl_compare_S5.txt`; FINDINGS item 9):

| Rank | Run | n | Reward | Caught | Breaches | Collected | Defence success (trimmed) | vs mode A (Welch p) |
|---|---|---|---|---|---|---|---|---|
| 1 | `+v4A_std` (mode A) | 12 | 134.1 ± 14.7 | 4.6 | 1.5 | 20.5 | 75.2 % | — |
| 2 | `+v4B_std` (mode B) | 12 | 116.9 ± 3.0 | 3.3 | 2.5 | 19.2 | 56.1 % | −17.1 (0.002) |

Trimmed: 118.0 ± 1.6 against 138.3 ± 12.0, −20.3 (p < 0.001); same 6 seeds: 115.7 ± 3.7 against 143.2 ± 10.3, −27.5
(p = 0.001). Mode A beats mode B **solidly** in every view.

**Sensor sweep, 3 seeds (1001 / 1005 / 1007), Welch against `tr_Bego_v4` on the same seeds**
(`ablations/v4/_tables/data/obs_compare_S5.txt`, was `results_v4/obs_compare_S5.txt`; the range of the `r2` arm is
`fov_range_m: 2.0` in its `effective_config.yaml`):

| Rank | Run | Cone | Reward | vs default cone (Welch p) |
|---|---|---|---|---|
| 1 | `tr_Bego_v4_c120r325` | 120°, 3.25 m | 135.9 ± 6.4 | +22.8 (0.011) |
| 2 | `tr_Bego_v4_c120r2` | 120°, 2 m | 133.8 ± 3.0 | +20.6 (0.002) |
| 3 | `tr_Bego_v4_c60` | 60° | 115.6 ± 2.0 | +2.4 (0.364) |
| 4 | `tr_Bego_v4_c90` | 90° | 114.3 ± 3.8 | +1.2 (0.704) |
| 5 | `tr_Bego_v4` | 120°, 1.126 m (default) | 113.1 ± 3.5 | — |
| 6 | `tr_Bego_v4_c30` | 30° | 111.1 ± 2.3 | −2.0 (0.455) |

**Reading.**
- **The loss is in defence.** Mode B catches fewer invaders (3.3 against 4.6) and lets more reach home (2.5
  against 1.5); collection is almost unchanged (19.2 against 20.5). Research log §9.3 found the reason on the
  pre-v4 runs: in mode B the invader is almost always sensed, but once sensed it is caught only about 55 % of the
  time against 79 % in mode A, because the reported position lags by 1–2 steps × 0.05 sim, about the catch distance
  (0.08 sim).
- **Range matters, angle does not.** Narrower or wider cones at the default range stay within ±2.4 of the default;
  a 2 m or 3.25 m range adds 20.6 to 22.8 points, taking mode B from 113.1 to 133.8–135.9, against 148.4 for mode A
  (`tr_A_v4`) on the same seeds 1001 / 1005 / 1007 (same file). A longer cone sees the invader earlier, which leaves time to absorb
  the delay. These are 3-seed results.
- **Mode B is very consistent** (std 3.0 over 12 seeds), like radius 0.2, but at a lower mean. Why its seeds vary so
  little has not been measured.
- **Older DyCon versions scored higher in mode B than v4**: 124.3 ± 1.5 (`tr_Bego2`, 3 seeds) and 124.2 ± 4.0
  (`tr_Bego3`, 5 seeds) (`archive/pre-v4/data/tr_Bego2`, `tr_Bego3`, was `results/`; numbers from
  `results/2026-12-16_v42_report/data/04_all_runs_ranked_S5.txt`). They were not run on the same seed sets as
  `+v4B_std` and were not tested against it.
- **No v4.2 mode-B run exists yet** (Research log §23.7, item 10).

### 5.6 Generalisation: team size and several invaders

The models are always **trained with teams of 3 to 5 agents** (`n_t_train: [3, 5]`) and one invader. S3 and S4 test them with 3 and 4 agents, so
they test new robots (skills, speeds), not new team sizes;
S5_inv2 and S5_inv3 with 5 agents and 2 or 3 simultaneous invaders. Every run keeps the **same 10 seeds** on every set
(the seeds trimmed on S5 are removed everywhere). Source: `results/2026-12-16_v42_report/data/17_task_success_plus_runs_all_sets.md`
(was `r_evals/v42_report_20261216/17_task_success_plus_runs_all_sets.md`). Welch against v4.2 on the same set.

| Set | Rank | Method | n | Reward | Defence success | Collected | vs v4.2 (Welch p) |
|---|---|---|---|---|---|---|---|
| S5 | 1 | COPA | 10 | 169.4 ± 10.7 | 86.2 % | 20.2 | +21.5 (< 0.001) |
| | 2 | **v4.2** | 10 | **147.9 ± 7.5** | 79.6 % | 22.5 | reference |
| | 3 | v4 | 10 | 138.3 ± 12.0 | 75.2 % | 21.0 | −9.6 (0.049) |
| | 4 | A-QMIX | 10 | 108.3 ± 7.0 | 63.5 % | 15.7 | −39.6 (< 0.001) |
| S4 | 1 | COPA | 10 | 139.4 ± 9.9 | 79.9 % | 16.6 | +18.2 (< 0.001) |
| | 2 | **v4.2** | 10 | **121.2 ± 6.5** | 72.9 % | 18.4 | reference |
| | 3 | v4 | 10 | 112.5 ± 10.6 | 67.8 % | 17.2 | −8.7 (0.043) |
| | 4 | A-QMIX | 10 | 86.8 ± 5.3 | 56.0 % | 12.8 | −34.3 (< 0.001) |
| S3 | 1 | COPA | 10 | 106.7 ± 8.2 | 70.1 % | 12.9 | +16.2 (< 0.001) |
| | 2 | **v4.2** | 10 | **90.5 ± 6.2** | 63.3 % | 14.1 | reference |
| | 3 | v4 | 10 | 83.4 ± 8.9 | 58.8 % | 13.1 | −7.0 (0.057) |
| | 4 | A-QMIX | 10 | 63.7 ± 4.7 | 47.6 % | 9.9 | −26.7 (< 0.001) |
| S5_inv2 | 1 | COPA | 10 | 179.3 ± 12.4 | 82.0 % | 19.8 | +23.4 (< 0.001) |
| | 2 | **v4.2** | 10 | **156.0 ± 7.7** | 77.9 % | 21.7 | reference |
| | 3 | v4 | 10 | 145.2 ± 13.1 | 73.1 % | 20.5 | −10.8 (0.041) |
| | 4 | A-QMIX | 10 | 113.6 ± 6.6 | 64.0 % | 15.4 | −42.3 (< 0.001) |
| S5_inv3 | 1 | COPA | 10 | 187.6 ± 13.8 | 79.4 % | 19.3 | +25.6 (< 0.001) |
| | 2 | **v4.2** | 10 | **162.1 ± 7.9** | 76.0 % | 20.9 | reference |
| | 3 | v4 | 10 | 150.7 ± 13.4 | 71.7 % | 19.9 | −11.3 (0.036) |
| | 4 | A-QMIX | 10 | 118.5 ± 6.8 | 64.1 % | 15.1 | −43.5 (< 0.001) |

**Reading.**
- **The ranking is the same on all five sets**: COPA, v4.2, v4, A-QMIX. COPA's lead over v4.2 (+16.2 to +25.6) and
  v4.2's lead over A-QMIX (+26.7 to +43.5) are solid everywhere. v4.2's lead over v4 is between +7.0 and +11.3, with p from
  0.036 to 0.057: **suggestive on S5, S4, S5_inv2 and S5_inv3 (p 0.036–0.049), not significant on S3 (p = 0.057), and
  consistent in sign**. The five sets use the same checkpoints, so they
  are five views of one comparison, not five independent confirmations.
- **Smaller teams.** Every method loses reward with fewer agents, as expected: fewer agents collect less and
  defend less. No method collapses, as expected: 3 and 4 agents are also seen in training. v4.2's defence success falls from
  79.6 % (S5) to 63.3 % (S3), COPA's from 86.2 % to 70.1 %.
- **More invaders raise the reward**, because each catch pays +4 and the invaders walk through the agents'
  working ring. COPA gains most (169.4 → 187.6), v4.2 next (147.9 → 162.1). v4's map holds **one invader slot**:
  with several invaders it tracks only the nearest seen one (`dycon4/tasks.py:77-84`), and the intercept job
  follows one invader at a time. So the v4 and v4.2 multi-invader numbers are a lower bound for a design that tracks
  all of them (Research log §21: multi-invader map postponed).
- **Earlier 5-seed version of the same question** (2026-12-04 runs; FINDINGS items 8, 12, 13, 15, 21–24; Welch, v4 5
  seeds against A-QMIX 10 or COPA 5): v4 beat A-QMIX on S3 (+19.30, p = 0.0045), S4 (+25.29, p = 0.0019),
  S5_inv2 (+30.02, p = 0.0028) and S5_inv3 (+30.36, p = 0.0028); COPA beat v4 on S5_inv2 (p = 0.0418) and S5_inv3
  (p = 0.0458) and was ahead, not significantly, on S3 (p = 0.0556) and S4 (p = 0.0584). Paired over the 5 seeds
  the two runs share, COPA's lead is significant on all four sets (S3 0.027, S4 0.027, S5_inv2 0.027, S5_inv3 0.038;
  "same seeds p" column of `archive/v5/data/v5fl_generalisation_table.txt`, was `results_v5/v5fl_generalisation_table.txt`).
  The 10-seed table above agrees with all of these and supersedes them.
- **One oracle does not gain from more invaders.** In the 5-seed invader table
  (`ablations/v4/_tables/data/invaders_S5.txt`, was `results_v4/invaders_S5.txt`), A-QMIX-full `tr_AQF2` goes
  148.5 → 148.3 → 146.1 from 1 to 3 invaders while COPA goes 162.7 → 179.6 and v4 142.5 → 155.3; its defence
  success drops from 75 % to 61 %. Seeing every invader is not enough without a way to split the chases; COPA's coach
  and DyCon's jobs both provide one.
- **v5 FL (archived) generalises like v4** (`archive/v5/data/v5fl_generalisation_table.txt`, was
  `results_v5/v5fl_generalisation_table.txt`): against v4, −0.9 (p = 0.867) on S3, −2.0 (p = 0.751) on S4, −1.4
  (p = 0.858) on S5_inv2, −0.9 (p = 0.907) on S5_inv3.
- **The dynamic sets D3→5, D5→3 and Dvar** (team changes during the episode) have **not been evaluated** on any v4,
  v4.2 or baseline checkpoint (no such evaluation folder exists under the runs); see Part 7.

### 5.7 Robustness at test time

The same trained policy is evaluated under a stress it was not trained for; the number is the change of the S5
reward against that seed's normal evaluation. Training used a per-episode loss probability drawn from U(0, 0.3)
(Research log §2.6; Part 3.12), so a fixed loss of 0.3 is at the training edge and 0.6 and 0.9 are beyond it.
Source: `ablations/v4/_tables/data/robustness_S5.txt` and `ablations/A-QMIX/_tables/data/fair_robustness_S5.txt`
(was `results_v4/`); test definitions `dycon4/robustness.py:14-21`.

| Run (seeds) | Loss 0.3 | Loss 0.6 | Loss 0.9 | No averaging (eps0) | Maps not merged | Both | **No messages (K0)** |
|---|---|---|---|---|---|---|---|
| A-QMIX-full + radio `tr_AQF_comm` (5) | −0.1 | +1.3 | +2.0 | – | – | – | −0.3 |
| v4 mode B `tr_Bego_v4` (5) | −0.3 | +0.0 | −0.4 | −0.9 | −2.1 | −1.9 | −5.5 |
| **v4 mode A `tr_A_v4` (5)** | −0.0 | −0.7 | −2.7 | −2.5 | −0.5 | −2.0 | **−6.2** |
| pre-v4 DyCon `tr_A2` (3) | +0.3 | +0.7 | −2.4 | −0.4 | – | – | −7.2 |
| A-QMIX + memory + radio `tr_AQ_comm` (5) | −0.4 | −0.5 | −6.9 | – | – | – | −19.0 |
| pre-v4 DyCon, no plan losses `tr_A_abl_noplan` (5) | −0.2 | +0.2 | −4.3 | −3.8 | – | – | −36.0 |
| pre-v4 DyCon, mode B `tr_Bego3` (5) | −0.3 | −0.2 | −3.3 | −3.4 | – | – | −39.0 |

Sorted by the K0 column, least damage first. "–" = the test does not apply to that run. A-QMIX `tr_AQMIX1` (10
seeds) has only the loss-0.9 test, with change +0.0: it sends no messages, so this row is a check of the evaluation
code, not a result (`robustness_S5.txt`).

**Significance** (paired over the same 5 v4 checkpoints, FINDINGS items 11, 16, 33): no messages −6.15 (p = 0.0067,
solid); no averaging −2.54 (p = 0.0026, solid); maps not merged −0.52 (p = 0.3554, not significant). The packet-loss
columns have no test in any result file.

**Plan knockouts on trained v4** (paired over 6 checkpoints, `results/2026-12-10_plan_knockout/data/knockout_summary.txt`,
was `r_evals/plan_knockout_20261210/knockout_summary.txt`): target features τ = 0: −4.9 (p = 0.034); job vector z
uniform: −0.1 (p = 0.702); both: −5.2 (p = 0.040).

**Reading.**
- **v4 degrades gracefully.** With no messages at all it loses 6.2 points (its normal mean on these 5 seeds is
  142.5, `ablations/v4/_tables/data/compare_S5.txt`), and at 90 % packet loss it loses 2.7. Most of v4's reward is in each agent's own encoder, GRU and
  map; the messages add a few points on top.
- **The A-QMIX + radio baseline depends far more on its messages**: −19.0 without them against v4's −6.2, although
  it scores lower. Without a plan, its agents had to rely on the raw messages; v4's plan and map make each agent more
  self-sufficient. The pre-v4 runs are the extreme cases (−36.0 without plan losses, −39.0 for pre-v4 mode B): their
  agents read a learned summary ψ of the teammates' observations instead of an explicit map, and lose most of what
  they know when it stops arriving (Part 6.9).
- **The test-time stresses are measured on v4's first 5 seeds only** (`tr_A_v4` = seeds 1001–1009 of `+v4A_std`), the
  early seeds, which score higher on average than the later ones (§5.2, reading 8). Whether the weak later seeds degrade the same way is not known.
- **The test-time consensus effect is real but small**: switching the averaging off costs 2.5 points with
  p = 0.003. This is the most certain consensus effect in the project, and it is an effect on a policy trained with
  consensus, not evidence that training with consensus is better (that is §5.2, reading 5).
- **In the trained v4 the job vector itself carries almost nothing at test time** (z uniform: −0.1); the decoded
  target τ carries the plan's value (−4.9). The plan matters mainly during training (Research log §17; Part 6).
- **No robustness tests exist yet for v4.2** (Research log §23.7, item 11).

### 5.8 Homogeneity: do the agents split the work?

Greedy replays of the first 10 S5 scenarios, best_val, every seed. The gate measure is the fraction of pairs of
**not-carrying** agents that head to the same target (within 0.05). Lower = more complementary. Sources:
`ablations/v4.2/_tables/data/v42_homogeneity.txt` (was `results_v42/v42_homogeneity.txt`),
`archive/v5/data/v42_latent_homogeneity.txt` (was `results_v42/v42_latent_homogeneity.txt`), and the split by target
kind from `archive/v5/data/v5fl_plan_vs_behaviour_20261214/README.md` and `pairs_v42_jobs.log` in the same folder
(was `r_evals/v5fl_plan_vs_behaviour_20261214/`).

| Rank | Run | Seeds | Same-target pairs (gate measure) | … on a resource | … on home | Same-job pairs | Distinct jobs per step |
|---|---|---|---|---|---|---|---|
| 1 | v4 r0.2 (`+v4A_obs02`) | 12 | 0.17 [0.08–0.21] | – | – | 0.47 | 2.32 |
| 2 | v4 (`+v4A_std`) | 12 (6 for the split) | 0.18 [0.14–0.25] | 0.17 | 0.00 | 0.48 | 2.29 |
| 3 | **v4.2** (`tr_A_v42`) | 6 | **0.32** [0.27–0.38] | **0.29** | 0.00 | 0.46 | 2.33 |
| 4 | v4.2 latent (archived) | 3 | 0.48 [0.45–0.53] | 0.19 | 0.26 | 0.33 | 2.78 |
| 5 | Mag1 (archived) | 6 | 0.53 (split file) | **0.08** | 0.44 | – | – |
| 6 | v5 EB (archived) | 6 | 0.53 [0.43–0.58] | – | – | 0.53 | 2.14 |
| 7 | v5 FL (archived) | 12 (6 for the split) | 0.62 [0.51–0.71] | 0.15 | 0.45 | 0.51 | 2.22 |

The "all" column of the split file (`pairs.py`) differs slightly from the gate column (`homogeneity.py`) for the
same runs (v4 0.20, v4.2 0.34, v5 FL 0.63); the gate column is from the homogeneity tables.

**Two numbers for v4.2 latent.** The gate decision used `archive/v5/data/gate_3seeds.txt` (was
`results_v42/gate_3seeds.txt`; row `v42_3seeds` 0.47 [0.42–0.53], "GATE FAILED: mean target_pair_same = 0.466"),
written 2026-12-13 09:47 (json). Row 4 above comes from `archive/v5/data/v42_latent_homogeneity.txt` (was
`results_v42/v42_latent_homogeneity.txt`; row `v42` 0.48 [0.45–0.53]), written 11 minutes later (json 09:58). They
are two separate runs of the same measure on the same 3 seeds; the files do not record why they differ by 0.01 (the
other columns differ too, e.g. distinct jobs 2.81 against 2.78). Elsewhere in this report 0.466 / 0.47 cite the gate
file and 0.48 cites the later table; both are above the 0.25 bar.

**Significance.** v5 FL against v4: +0.44, p < 0.0001; v5 EB against v4: +0.35, p < 0.0001 (Welch on per-seed
fractions; FINDINGS items 1 and 4). **No test exists for v4.2 against v4.** On the same 6 seeds, v4.2's per-seed
resource fractions (0.26–0.35) and v4's (0.14–0.21) do not overlap (`pairs_v42_jobs.log`, `pairs_v4.log`).

**Reading.**
- **The gate measure mixes two things.** The v5 and Mag1 runs point idle agents at **home** as a "no particular
  target" default (v5 FL: 61 % of free-agent steps have home as target, and only 5 % reach it within 12 steps), and
  every such pair counts as a collision. v4's default, the scout job, gives each scout a different ring point, so it
  never counts. The fair measure is the **resource** column (README of `v5fl_plan_vs_behaviour_20261214`).
- **On resources, v4.2 shares targets more than v4** (0.29 against 0.17) while scoring higher. A suspected cause,
  not checked: several agents hold the same harvest job and only one resource of that colour is known, so v4's
  greedy matching (Part 4.4) has nothing to separate them onto (Research log §23.4).
- **Complementarity of declared targets does not track reward in this data.** Mag1 has the fewest shared resource
  targets (0.08) and v4.2 the most among the explicit-job runs (0.29), yet both score above v4. Three runs are
  not a test, but they are enough to say that this measure alone does not explain the reward differences.
- **v4's complementarity comes from its hand-coded matching**, not from the consensus: job labels are shared about
  equally in all runs (0.46–0.53 same-job pairs), while target sharing differs threefold (Research log §16.4).
- The measure counts **declared** (decoded) targets, not where the agents actually go.

### 5.9 Archived and failed methods (record)

These methods are no longer developed. Their numbers stay here so that the tier lists above are complete and the
history is checkable. All seeds, Welch against `+v4A_std` (12 seeds, 134.1 ± 14.7).

| Rank | Run | Method | n | Reward | vs v4 (Welch p) | Status and source |
|---|---|---|---|---|---|---|
| 1 | `+mag1A` | DyCon_Mag1 (MAGNET field over v5 EB claims) | 12 | 153.0 ± 11.6 | +19.0 (0.002) | archived; batch caveat (§5.11); `archive/mag/data/mag1_12_compare_S5.txt` (was `results_mag1/`) |
| 2 | `+v5A_fl` | v5, fully latent jobs | 12 | 140.2 ± 15.4 | +6.1 (0.332) | archived: homogeneous targets (§5.8); `archive/v5/data/v5fl12_compare_S5.txt` (was `results_v5/`) |
| 3 | `tr_A_v5_eb` | v5, entity-based jobs | 6 | 135.1 ± 10.3 | +1.0 (0.867) | archived; `archive/v5/data/v5_compare_S5.txt` |
| 4 | `tr_A_v42_latent` (`tr_A_v6` in older tables) | v4.2 consensus with latent jobs | 3 | 132.9 ± 10.5 | −1.2 (0.881) | failed the homogeneity gate (0.47 > 0.25, Research log §21); `ablations/v4.2/obs02/data/v42_obs02_compare_S5.txt` |
| 5 | `tr_A_mag3` | Magnet3, stage 1 | 3 | 77.6 ± 32.8 | −56.5 (0.090) | stopped: field correlation 0.40 against the 0.8 bar; `archive/mag/data/mag3_compare_S5.txt` (was `results_mag3/`); decision in `r_evals/campaign_20261217/week_2026-12-18.md` (no dry-run entry) |
| 6 | `tr_A_umbra1` | UMBRA-lite V0 (agree on prices) | 6 | 23.5 ± 10.3 | −110.5 (< 0.001) | failed badly; code and results deleted; FINDINGS item 2; record in `docs/UMBRA_IMPLEMENTATION.md` §17 |
| 7 | `tr_A_mag2` | Magnet2 | 2 | 15.2 ± 0.1 | −118.9 (< 0.001) | field collapses in the first 100k steps, agents idle, nothing collected (Research log §21); `ablations/v4.2/_reference/data/v42_compare_S5.txt`; on its own 2 seeds against v4's same 2: −118.1 (p = 0.055), `archive/mag/data/mag2_compare_S5.txt` (was `results_mag2/mag2_compare_S5.txt`) |

Notes:
- Mag1's same 6 seeds give 145.3 ± 11.8, +2.1 against v4 (p = 0.748); its 12-seed lead comes from the later seeds
  (§5.11).
- v5 FL against v4 on the same 6 seeds: −4.8 (p = 0.628); trimmed 145.1 against 138.3, +6.8 (p = 0.205). v5 matches v4
  without the task-specific job layer, but its targets are homogeneous (§5.8).
- The pre-v4 DyCon results (3 seeds, Research log §12) are kept in the Research log; the best of them, `tr_A2`
  (126.9 ± 4.3), was below v4 (`tr_A_v4` 142.5 ± 11.4 on 5 seeds;
  `ablations/v4/_tables/data/compare_S5.txt`, was `results_v4/compare_S5.txt`).

### 5.10 What is established and what is not

| # | Claim | Evidence (test, n) | Verdict |
|---|---|---|---|
| 1 | COPA (omniscient coach) beats every decentralised method at radius 0.1 L | v4: +30.8, Welch p < 0.001 (12 v 12); v4.2: +20.3, p = 0.001 (12 v 12); all 5 test sets p < 0.001 against v4.2 (10 v 10) | **solid** |
| 2 | A wider view (0.2 L) helps v4 and makes training consistent | +20.7, Welch p < 0.001 (12 v 12); std 3.2 against 14.7 | **solid** |
| 3 | v4 beats A-QMIX | +21.1, Welch p = 0.001 (12 v 12); same on S3 / S4 / inv2 / inv3 | **solid** |
| 4 | Mode A beats mode B for v4 | +17.1, Welch p = 0.002 (12 v 12) | **solid** |
| 5 | Communication helps a trained v4 at test time | no messages −6.15, paired p = 0.0067; no averaging −2.54, p = 0.0026 (5 seeds) | **solid, but small** (a few points on a reward of about 140) |
| 6 | v4.2 beats v4 at radius 0.1 L | paired +10.6, p = 0.023 (12); Welch p = 0.054 (all) / 0.049 (trimmed); paired p = 0.230 (first 6 seeds); +7.0 to +11.3 on the five test sets, p 0.036–0.057 (S3 p = 0.057 is not significant; the other four 0.036–0.049) | **suggestive**: consistent in sign, never p < 0.01 |
| 7 | v4.2 equals v4 at radius 0.2 L | paired +0.5, p = 0.853 (6) | no difference detectable |
| 8 | v4's plan and consensus beat almost the same information without them (`+AQMIX_memComm`) | +8.8, Welch p = 0.079 (all); p = 0.022 (trimmed); p = 0.005 (first 6) | **borderline** |
| 8b | v4.2 beats almost the same information without a plan (`+AQMIX_memComm`) | +19.3 [12.4, 26.3], paired p = 0.0001 (12); higher on 11 of 12 | **solid** |
| 9 | Training v4 with consensus beats training it without | −4.1, Welch p = 0.453 (all); p = 0.017 only after trimming, which removed v4's two worst and noCons's two best seeds | **not established** |
| 10 | v4.2's claim exchange is needed | noCons +1.9, paired p = 0.698 (6) | **not supported** (Part 6) |
| 11 | v4.2's targets are more homogeneous than v4's on resources | 0.29 against 0.17; per-seed ranges do not overlap; no test in a file | **likely, untested** |
| 12 | v5's targets are more homogeneous than v4's | +0.44 (FL), +0.35 (EB), p < 0.0001 | **solid**, but mostly the home default (§5.8) |
| 13 | Mag1 beats v4 | +19.0, Welch p = 0.002 (12 v 12); +2.1, p = 0.748 on the first 6 seeds | **in doubt**: the gain comes from the later seeds (§5.11) |
| 14 | Full observation with memory is the ceiling of this task | `tr_AQF_mem` 177.8 against v4 142.5, +35.3, Welch p = 0.001 (4 v 5), without the collapsed seed 1003 (29.6), which was removed after the result; with all 5 seeds 148.2, +5.6, p = 0.86 | **suggestive**: it shows what is reachable, not a reliable mean (§5.2, 5-seed table) |
| 15 | v4.2's hand-coded map merge beats a learned merge | lmerge −6.2, paired p = 0.139 (6) | **not significant** (the arm without map sharing is row 16) |
| 16 | v4.2 needs the shared map (added 20:12 JST) | noMap −12.6, paired p = 0.077, Welch p = 0.033 (6); lower on 5 of 6 seeds (`ablations/v4.2/noMap/data/v42_noMap_paired.txt` (by rule; was `results_v42/v42_noMap_paired.txt`)) | **suggestive**: Welch significant, paired not (Part 6.10) |

**The short version.** Information decides most of the ranking: COPA's global coach is first, a larger view
lifts the decentralised methods and closes the gaps between them (COPA, on 3 seeds, did not gain, §5.4), and the
best arm of all is the 5-seed oracle that sees everything and remembers it (§5.2). Among the decentralised methods at the small radius, DyCon
v4.2 is the best of the developed versions, above v4 by about 10 points with suggestive significance, mostly by
avoiding v4's bad seeds. That the consensus *itself* is the reason is not shown by any training ablation; the
clearest consensus effects are small test-time knockouts on a policy trained with it.

### 5.11 Caveats

1. **Seeds.** The seed std is 10–15 at radius 0.1 L. With 6 seeds against 12, only gaps of about 17 points are
   detectable at 80 % power (Research log §16.2); Research log §14.1 gives the seeds needed per comparison. Every "not significant" in this part should be
   read as "not detectable with these seeds".
2. **Unequal and overlapping seed sets.** 3-, 5-, 6- and 12-seed runs are mixed in the project's tables. The 5- and
   6-seed runs are the first seeds of the 12-seed runs (§5.1), so they are not separate replications. Means over
   different seed sets are not comparable (§5.2, reading 8).
3. **Batch gap in Mag1.** The 6 later seeds of `+mag1A` (1013–1023) scored 156.8 to 165.2; four of its 6 original
   seeds scored 136.0 to 143.1 (`archive/mag/data/mag1_12_compare_S5.txt`). On the original 6 seeds Mag1 is +2.1
   (p = 0.748) against v4; its 12-seed +19.0 (p = 0.002) depends on the later batch. No configuration or training
   code difference between the batches is recorded in a result file. The same direction is **not** seen for v4 or
   v4.2, whose later seeds were weaker than their first ones (§5.2, §5.3). Until the batch effect is explained,
   the Mag1 12-seed number should not be used as evidence.
4. **Trimming.** The outlier rule is fixed and symmetric per run, but it can favour one side of a comparison
   (§5.2, reading 5). All-seeds numbers are the main result everywhere in this part.
5. **Multiple comparisons.** About 41 comparisons in FINDINGS alone and more since, with no correction. A single
   p between 0.01 and 0.05 is a hint (FINDINGS header).
6. **Paired tests assume** that a seed number has the same effect on two different methods; this is plausible
   (same scenario streams) but not verified. Where the paired and the Welch test disagree (v4.2 vs v4: 0.023
   against 0.054), both are reported.
7. **GPU non-determinism.** DyCon trainings are not bitwise reproducible (Research log §15); a rerun of a seed gives a
   slightly different number.
8. **A-QMIX-full** has only 5 seeds, one of them weak (100.0); `tr_AQF_mem` (177.8 ± 7.3, 4 seeds) excludes one
   collapsed seed (29.6) by a user decision of 2026-11-30 (`fair_compare_S5.txt`). These oracle numbers bound what
   full observation can give; they are not head-to-head results.
9. **3-seed tables** (radius 0.2 baselines, mode-B sensor sweep, larger radii, v4.2 latent, Mag3) indicate a
   direction at most.
10. **Missing evaluations.** No dynamic-team sets (D3→5, D5→3, Dvar) for any current model; no robustness, mode-B,
    or multi-invader-map results for v4.2. v4.3 has S5 results only (Part 6.15). The 2026-12-17 campaign (v4.2 noMap, K5 and
    the coefficient arms) ended on 2026-12-23; its results are in Parts 6.10 and 6.13.
    State on 2026-12-18 (weekly report of 10:00, same file, no dry-run entry; and `results_v42/chain_v42_noMap.log`,
    new path `ablations/v4.2/noMap/data/` by rule):
    - done: Mag3 stage 1 (STOP), v4.2 `noCons`, v4.2 `lmerge` (§5.3; Part 6.10);
    - training: `tr_A_v42_noMap`, **no map sharing** (`v4.share_map: false`, read at `dycon4/agent.py:59`, merge
      skipped at `dycon42/agent.py:279` in this tree; added by the user on 2026-12-18 and
      started 08:52 JST). At 14:55 JST 3 of 6 seeds had finished training and none had an S5 evaluation, so there is
      no number to report. It is the opposite of `noCons`: claims on, maps not merged;
    - queued: `tr_A_v42_K5`, then the 9 coefficient arms (λ_job / λ_pred / λ_int × 0, 0.2, 0.3; Part 6.12); expected
      end about Wed 23 Dec (weekly report);
    - not in this campaign: `noMapMem` (no map memory, `dycon42/config/v42_noMapMem.yaml` on this branch) and the
      other learned-layer arms of `docs/ABLATION_PLAN_LEARNING_LAYERS.md`, which are plans only.

    Update, 2026-12-18, 20:12 JST (`chain_v42_noMap.log:8256-8257`, `chain_v42_K5.log:5`, both by rule under
    `ablations/v4.2/<arm>/data/`): `tr_A_v42_noMap` is **done** (all seeds trained 18:41:48, evaluations done
    18:59:58): 138.1 ± 10.4, paired −12.6 against v4.2 (sd 14.0, p = 0.077), Welch p = 0.033 (`ablations/v4.2/noMap/data/v42_noMap_paired.txt` (by rule; was `results_v42/v42_noMap_paired.txt`);
    Part 6.10). `tr_A_v42_K5` is **training** since 19:00:00 (9.4 % of its steps at 20:12); the 9 coefficient arms
    are still queued behind it.

    **Update, 2026-12-23: the campaign is finished.** `K5` 150.4 (−0.3, n.s.) and the nine loss-weight arms are in
    Part 6.10 and Part 6.13. v4.3 is training.
11. **Validation scores are not results.** The training logs show best-Val numbers for runs still in training (for
    example the `noMap` seeds). Val uses 200 episodes of a different scenario set and is only the checkpoint selector
    (§5.1); no Val number is used as a result in this part.

---

## Part 6. Ablations

This part collects every ablation that has been trained or evaluated so far. They are grouped by method (v4, mode B of
v4, the A-QMIX family, the archived pre-v4 versions, v4.2), then by the question each one answers. Every group has a
tier table (best reward first, with a rank) with the test against its reference, and a paragraph "What it tells us".
After the results come the arms of campaign 2026-12-17 that are still running or queued (§6.10, §6.13, §6.14), and the
planned chain for the learned layers of v4.2 and for v4.3 (§6.15), whose full design is in
`docs/ABLATION_PLAN_LEARNING_LAYERS.md`. §6.16 ranks all the levers together.

The methods are described in Part 4 (v4 in Part 4.4, v4.2 in Part 4.5, v4.3 in Part 4.6, the A-QMIX variants in
Part 4.2), the environment and the two observation modes in Part 3 (Part 3.8 mode A, Part 3.10 mode B, Part 3.9 the
shared map), and the main results in Part 5. The older text that this part rewrites is kept verbatim in Appendix A
(Research log §9, §10.2, §12.4, §14, §15, §17, §18, §21, §22, §23.2 and §23.7).

**Status date.** Results and campaign status as of 2026-12-18, 14:53 JST (the last line of
`results_v42/chain_v42_noMap.log` in the live tree; new place `ablations/v4.2/noMap/data/chain_v42_noMap.log` by rule
`ARM`, `scripts/oneoff/reorganize_20261217.py:76`). **Updated at 20:12 JST** for the `noMap` result (finished 18:59,
§6.10) and for `K5` (training since 19:00, `ablations/v4.2/K5/data/chain_v42_K5.log`, was `results_v42/chain_v42_K5.log`).

### 6.1 How to read this part

**Conventions.**
- Every number comes from a result file, named under each table by its path in the new results layout, with the old
  path in parentheses. The mapping is `scripts/oneoff/reorganize_20261217_dryrun.txt`. Files written after the dry run
  (the v4.2 arms after `noCons`) get their new path from the rules of `scripts/oneoff/reorganize_20261217.py`: loose
  `v42_<arm>_*` files and `chain_v42_<arm>.log` go to `ablations/v4.2/<arm>/data/` (table `LOOSE`, lines 60-79, rule
  `ARM` on line 76), `campaign_*` and `chain_<date>.log` files to `ablations/v4.2/_tables/data/` (line 73), and
  `tr_A_v42_<arm>` folders go to `ablations/v4.2/<arm>/data/` (function `ablation`, lines 135-148).
- Rewards are S5 rewards (5 agents, unseen characteristics, 1 invader, 1000 stored episodes per seed), greedy policy,
  `best_val` checkpoint, mean ± std over the seed means. Mode A (visibility disc, radius 0.1 L) unless stated.
- Code paths follow the preface ("How to read this report"): relative to `src/marl-copa/`, line numbers of branch
  `reorg-v43`.

**Several references, not one.** The v4 ablations were run in four batches, each against the v4 seeds that existed at
the time, and the v4.2 arms have their own reference. A difference is only meaningful against the reference on the
**same seeds**:

| Reference | Seeds | S5 reward | Used by | Source |
|---|---|---|---|---|
| `tr_A_v4`, subset | 1001 / 1005 / 1007 | 148.4 ± 4.3 | memory, frozen, observation arms (3 seeds) | `ablations/v4/_tables/data/mem_compare_S5.txt` (was `results_v4/mem_compare_S5.txt`) |
| `tr_A_v4` | 1001-1009 (5) | 142.5 ± 11.4 | first consensus campaign (`eps0`, `K0`), fair baselines | `ablations/A-QMIX/_tables/data/fair_compare_S5.txt` (was `results_v4/fair_compare_S5.txt`) |
| `+v4A_std`, same 6 seeds | 1001-1011 | 143.2 ± 10.3 | 6-seed arms, paired view | `ablations/v4/_tables/data/v4abl_compare_S5.txt` (was `results_v4/v4abl_compare_S5.txt`) |
| `+v4A_std` | 1001-1023 (12) | 134.1 ± 14.7 | 6-seed arms, main Welch test | same file |
| `tr_A_v42` | 1001-1011 (6) | 150.7 ± 6.0 | every v4.2 arm (paired) | `ablations/v4.2/_reference/data/v42_vs_v4_paired.txt` (was `results_v42/v42_vs_v4_paired.txt`; per-seed values and mean); ± 6.0 from `ablations/v4.2/_reference/data/v42_compare_S5.txt` (was `results_v42/v42_compare_S5.txt`) |

The 3-seed subset of v4 (148.4) is 14.3 points above the 12-seed mean (134.1): it holds v4's two best seeds of twelve,
1005 (151.3) and 1007 (150.4), and 1001 (143.4, sixth of twelve) (per-seed values in `v4abl_compare_S5.txt`, section
"All seeds"). A 3-seed arm compared with this subset is compared fairly (same seeds), but its absolute reward should not
be set against the 12-seed number. If part of v4's good result on these seeds is luck specific to v4 (rather than seeds
that are easy for every method), the 3-seed losses below are overstated; three seeds cannot tell which.

**Tests.** The tables keep the test their source file reports:
- **Welch's t-test** on seed means (unequal variances) for trained arms. This is what every `*_compare_S5.txt` file
  prints, whether the seeds are shared or not.
- **Paired t-test** over the same seeds for the v4.2 arms (`dycon42/paired.py`, files `*_paired.txt`) and for test-time
  knockouts (the same checkpoint evaluated twice). For knockouts, pairing removes the seed effect. Between two trained arms it
  does not: the seed results are almost uncorrelated (median 0.02). The per-seed
  standard error is about 1 reward point with 1000 episodes, while the seed-to-seed std in this part's tables runs from
  1.3 (`tr_A_v4_obs02`, 3 seeds) to 31.8 (`tr_AQF2`, 5 seeds) (Research log §11: "the number of seeds is what limits
  every comparison").
- **All seeds kept** is the main reading; **outliers removed** (`dycon4/outliers.py`: the 2 seeds farthest from the
  median of 12, or 1 of 6; rule fixed by the user on 2026-12-02, recorded in `dycon4/config/excluded_seeds.yaml`) is a
  sensitivity check. Research log §15 shows why both are needed: trimming turned v4 vs no-consensus from −4.1
  (p = 0.45) into −12.1 (p = 0.017), because it removed v4's two worst seeds and the arm's two best.

**What a 6-seed arm can detect.** With n = 6 paired seeds the smallest significant mean difference is
2.571 · sd / √6. With the paired sd seen so far (8.7 to 13.4) that is about 9 to 14 reward points
(`docs/ABLATION_PLAN_LEARNING_LAYERS.md` §1.1). A "NOT_WORSE" decision (`*_paired.txt`: "WORSE only if the difference
is negative and p < 0.05") therefore means only "no significant loss was seen"; a true loss of up to about 10 points
could easily go unseen. It does **not** mean "equal".

**Many tests.** `results/2026-12-13_final_compare/data/FINDINGS.txt` (was `r_evals/final_compare_20261213/FINDINGS.txt`)
lists about 41 comparisons without correction for multiple testing and advises reading 0.01 < p < 0.05 as suggestive.
The same caution applies here: a single p just under 0.05 among a dozen arms is a lead, not a result.

---

### 6.2 v4: does the consensus matter?

**The arms.** v4 (Part 4.4) builds a plan (agent × 5 jobs) and averages the agents' copies over K = 3 rounds per step;
the same messages also carry each agent's map, which is merged by "freshest wins". The consensus ablations remove
different parts of this:

| Arm | What changes | What the agent still has | Config / flag |
|---|---|---|---|
| `eps0` (5 seeds) = `+v4A_noCons` (12 seeds) | no averaging of plan copies (ε = 0) **and** no agreement loss `L_acc` | messages, merged maps, its own guesses of the teammates' jobs | `dycon4/config/v4_eps0.yaml` (`consensus.eps: 0.0`, `loss.use_acc: false`) |
| `K0` | no rounds, so no messages at all: no plan copies, no map merge, no teammate data | its own sightings only | `v4.yaml` + `--K 0` (`results_v4/tr_A_v4_K0/launch.json`); the merge runs inside the rounds (`dycon4/agent.py:130-144`), so K = 0 also removes it |
| `c4` | the 3 rounds run only every 4 steps; in between an agent keeps its plan, sends nothing and re-decodes its target from its own map | everything, refreshed every 4 steps | `dycon4/config/v4_c4.yaml` (`v4.replan_every: 4`) |
| `cevent` | the rounds run only when some agent sees something new (new or re-appeared landmark, one seen gone, a teammate joining or leaving); the agents that hear the trigger join (1 hop) | everything, refreshed on events | `dycon4/config/v4_cevent.yaml` (`replan_every: 0`, `replan_on_events: true`); trigger in `dycon4/agent.py:184-200` |

**T6.2a. Timing and no-consensus arms, 6 or 12 seeds, all seeds kept, Welch vs `+v4A_std`.**

| Rank | Run | Seeds | Reward | vs `+v4A_std` (12 seeds) | Same 6 seeds: vs 143.2 | Outliers removed |
|---|---|---|---|---|---|---|
| 1 | `+v4A_std` (every step) | 12 | 134.1 ± 14.7 | | | 138.3 ± 12.0 |
| 2 | `tr_A_v4_c4` (every 4 steps) | 6 | 133.2 ± 14.1 | −0.9 (p = 0.905) | −10.0 (p = 0.194) | 137.0, −1.3 (p = 0.848) |
| 3 | `tr_A_v4_cevent` (on events) | 6 | 131.4 ± 12.3 | −2.6 (p = 0.694) | −11.8 (p = 0.103) | 127.4, −10.8 (p = 0.065) |
| 4 | `+v4A_noCons` (ε = 0, no `L_acc`) | 12 | 130.0 ± 11.2 | −4.1 (p = 0.453) | −13.1 (p = 0.075) | 126.2, −12.1 (p = 0.017) |

Sources: `ablations/v4/_tables/data/v4abl_compare_S5.txt` (was `results_v4/v4abl_compare_S5.txt`) for `c4` and
`cevent`; `ablations/v4/auxQ/data/auxq_compare_S5.txt` (was `results_v4/auxq_compare_S5.txt`) for `+v4A_noCons`
(the 12-seed run is stored in `ablations/v4/noCons_12seeds/data/+v4A_noCons`, was `results_v4/+v4A_noCons`).

**T6.2b. First consensus campaign (2026-11-26), 5 seeds (1001-1009), Welch vs `tr_A_v4` on the same seeds.**

| Rank | Run | Reward | vs `tr_A_v4` | vs A-QMIX (`tr_AQMIX1`, 10 seeds) |
|---|---|---|---|---|
| 1 | `tr_A_v4` (full) | 142.5 ± 11.4 | | +28.8 (p = 0.002) |
| 2 | `tr_A_v4_K0` (no messages) | 133.0 ± 12.3 | −9.6 (p = 0.240) | +19.2 (p = 0.024) |
| 3 | `tr_A_v4_eps0` (no consensus) | 128.6 ± 13.2 | −13.9 (p = 0.113) | +14.9 (p = 0.076) |

Sources: `ablations/A-QMIX/_tables/data/fair_compare_S5.txt` (section "vs DyCon v4") and
`ablations/v4/_tables/data/consensus_vs_comm_S5.txt` (was `results_v4/consensus_vs_comm_S5.txt`). That file splits the
effect: consensus (full − no consensus) +13.9 (p = 0.113), communication (no consensus − no messages) −4.3 (p = 0.605),
verdict "NOT SEPARABLE with these seeds". On 3 seeds (1001 / 1005 / 1007) `K0` was the only one of the two below v4
with p < 0.05: 125.8 ± 8.8, −22.6 (p = 0.030), against `eps0` 133.2, −15.2 (p = 0.240) (`mem_compare_S5.txt`).

**T6.2c. Test-time knockouts on trained v4 (same checkpoints, change of the S5 reward).** The policy is trained
normally; only the evaluation removes a part. Best (smallest loss) first.

| Rank | Knockout | What is removed at test time | Change | Test |
|---|---|---|---|---|
| 1 | packet loss 0.3 | 30 % of messages dropped (inside the training range U(0, 0.3)) | −0.0 (5 seeds) | none printed |
| 2 | `nomap` | received maps not merged | −0.5 | paired, 5 seeds, p = 0.355 |
| 3 | packet loss 0.6 | outside the training range | −0.7 (5 seeds) | none printed |
| 4 | `eps0_nomap` | no averaging and no map merge | −2.0 (5 seeds) | none printed |
| 5 | `eps0` | averaging off, messages kept | −2.5 | paired, 5 seeds, p = 0.0026 |
| 6 | packet loss 0.9 | 90 % of messages dropped | −2.7 (5 seeds) | none printed |
| 7 | `K0` | no messages at all | −6.2 | paired, 5 seeds, p = 0.0067 |

Sources: `ablations/v4/_tables/data/robustness_S5.txt` (was `results_v4/robustness_S5.txt`), row `tr_A_v4`; p-values
from `FINDINGS.txt` items 11, 16 and 33 (there −2.54, −6.15, −0.52). The flags are in `dycon4/README.md`, section
"Campaign: consensus or communication?". Packet loss during training is drawn per episode from U(0, 0.3)
(`dycon/config/dycon.yaml:46`), which is why 0.3 is "inside the training range".

The same knockouts on v4 in mode B (`tr_Bego_v4`, 5 seeds, same file) cost less for the averaging and more for the map:
`eps0` −0.9, `nomap` −2.1, `eps0_nomap` −1.9, `K0` −5.5, packet loss 0.9 −0.4 (no p-values printed).
`consensus_vs_comm_S5.txt` summarises this as a "consensus share" (drop without averaging / drop without messages):
41 % for v4 in mode A, 17 % in mode B. In mode B an agent sees only a forward cone (Part 3.10), so the teammates' map
entries are a larger part of what it knows, and losing them costs more than losing the agreement.

**What it tells us.** The agreement step of v4 is **not established** as a source of reward. On all seeds every arm
that weakens it (fewer rounds in time, or no averaging at all) is within 5 points of v4, and no test reaches p < 0.05.
The only significant training-time loss appears after trimming (`noCons` −12.1, p = 0.017), and §6.1 explains why that
number is fragile. The timing arms answer a practical question: renegotiating the plan every 4 steps, with the agents
silent in between, costs nothing measurable (−0.9 on all seeds), so most of v4's consensus traffic can be saved. The
knockouts point the same way from the other side: a trained v4 loses 2.5 points without averaging and 6.2 without any
message, so it **does** use the messages, and the averaging is a small but real (p = 0.0026) part of that use. The
mechanism behind "messages matter, averaging matters little" is visible in the knockout table: what a message brings
is information (teammates' positions, carried items and characteristics, which feed the decoded targets), more than
agreement. Note also that the trained `K0` arm is still 19.2 points above A-QMIX (p = 0.024, T6.2b): v4 without any
message keeps its map, its carried GRU and its explicit jobs, and those alone beat A-QMIX (see §6.3 and §6.8).

---

### 6.3 v4: which memory does it need?

**The arms.** v4 has two memories (`dycon4/README.md`, section "Memory ablations and several invaders"): the GRU state
`h`, carried for the whole episode, and the rule-based map, whose entries expire after 60 steps (resources), 30
(invader) and 10 ("gone" facts) (`dycon4/config/defaults.yaml:32-34`). `v4.gru_reset_every: k` zeroes `h` at every
multiple of k steps (`dycon4/agent.py:154-155`), in training and in evaluation; `v4.ttl_*` shortens the map lifetimes.

| Arm | GRU | Map lifetimes | Why | Config |
|---|---|---|---|---|
| `gru5` | zeroed every 5 steps | 60 / 30 / 10 | how much the learned memory carries | `dycon4/config/v4_gru5.yaml` |
| `mapS` | carried | 10 / 15 / 5 | how much the explicit memory carries | `dycon4/config/v4_mapshort.yaml` |
| `gru5_mapS` | zeroed every 5 steps | 10 / 15 / 5 | both | `dycon4/config/v4_gru5_mapshort.yaml` |
| `gru73` | zeroed every 73 steps (half an episode of 145) | 60 / 30 / 10 | deployment: a real mission has no episode end, so `h` would run far past the 145 steps it was trained on; a periodic reset is the simplest guard | `dycon4/config/v4_gru73.yaml` |
| `gru37` | zeroed every 37 steps (a quarter) | 60 / 30 / 10 | same | `dycon4/config/v4_gru37.yaml` |

The deployment values come from the user's rule: a reset every 60 s would be 600 steps, more than an episode, so half
and a quarter of an episode were used instead (comment in `v4_gru73.yaml:2`).

**T6.3a. Short memories, seeds 1001 / 1005 / 1007, Welch vs `tr_A_v4` on the same seeds.**

| Rank | Run | Reward | Caught / breaches | Collected / delivered | vs `tr_A_v4` |
|---|---|---|---|---|---|
| 1 | `tr_A_v4` | 148.4 ± 4.3 | 5.2 / 1.1 | 22.4 / 20.3 | |
| 2 | `tr_A_v4_gru5_mapS` | 135.4 ± 21.5 | 4.7 / 1.5 | 20.5 / 18.6 | −13.0 (p = 0.406) |
| 3 | `tr_A_v4_mapS` | 130.7 ± 16.3 | 4.6 / 1.6 | 19.8 / 17.9 | −17.7 (p = 0.196) |
| 4 | `tr_A_v4_gru5` | 123.4 ± 6.6 | 4.0 / 2.0 | 19.6 / 17.7 | −25.0 (p = 0.008) |

Source: `ablations/v4/_tables/data/mem_compare_S5.txt` (was `results_v4/mem_compare_S5.txt`). Per seed, `gru5` is
131.0 / 119.0 / 120.2 against 143.4 / 151.3 / 150.4: lower on every seed.

**T6.3b. Deployment resets, 6 seeds, Welch vs `+v4A_std`.**

| Rank | Run | Reward (all 6) | Caught / breaches | vs `+v4A_std` (12) | Same 6 seeds (vs 143.2) | Outliers removed |
|---|---|---|---|---|---|---|
| 1 | `+v4A_std` (never reset) | 134.1 ± 14.7 | 4.6 / 1.5 | | | 138.3 |
| 2 | `tr_A_v4_gru73` | 130.1 ± 11.9 | 4.0 / 1.9 | −4.0 (p = 0.548) | −13.1 (p = 0.069) | 127.5, −10.8 (p = 0.122) |
| 3 | `tr_A_v4_gru37` | 128.7 ± 13.1 | 4.3 / 1.8 | −5.3 (p = 0.452) | −14.5 (p = 0.061) | 125.2, −13.1 (p = 0.065) |

Source: `ablations/v4/_tables/data/v4abl_compare_S5.txt`. Collected / delivered: `gru73` 20.4 / 18.6, `gru37`
20.0 / 18.2, v4 20.5 / 18.6 (same file, "All seeds").

**What it tells us.** The learned memory matters when it is cut short: a 5-step memory window costs 25 points on every
seed (p = 0.008), the largest significant loss of any v4 training ablation on 3 seeds. The explicit map is the safer
memory: shorter lifetimes cost 17.7 points but not significantly (one seed, 1007, is almost unaffected: 148.9 against
150.4). The combined arm (`gru5_mapS`) scores above `gru5` alone; removing more memory is unlikely to help, and its
spread (± 21.5, per seed 142.1 / 111.3 / 152.7) says the order of these two arms is noise on 3 seeds. For deployment
the answer is reassuring: resetting `h` every 37 or 73 steps loses 4 to 5 points on all seeds (not significant), with
the expected order (more resets, lower reward). The loss sits in defence (fewer catches, more breaches), not in
collection, which fits the mechanism: an interception needs the invader's track over many steps, while a harvest job
can be re-derived from the map after a reset. On the same 6 seeds the gap is wider (−13 / −14.5, p ≈ 0.06), so a cost
of about 10 points cannot be excluded. Practical reading: periodic GRU resets of about half an episode are a workable
deployment guard, and the map carries most of the memory that matters for harvesting.

---

### 6.4 v4: is the plan needed as an input to the action?

**The question.** At test time, removing the plan from a trained v4 costs little (T6.4b). Does that mean the plan is
unnecessary, or does it matter while the policy learns? Two training arms separate this:

| Arm | Acting Q-head | Plan | Training signal of the plan | Code |
|---|---|---|---|---|
| `noplanQ` | `Q = MLP(h)`; GRU input `[e; a_prev]`; own map as 8 encoder tokens; `c` in the encoder | still computed and averaged | only `L_acc`, `L_MI`, `L_coh`; `L_job` off | `dycon4/agent_noplan.py`, `dycon4/config/v4_noplanq.yaml` (`plan_to_q: false`) |
| `auxQ` | as `noplanQ` | as `noplanQ` | an auxiliary critic `q_aux([h; z; τ])` with its own mixer and TD loss, never used for acting, plus v4's `L_job` on `q_aux` | `dycon4/agent_auxq.py`, `dycon4/config/v4_auxq.yaml` (`aux_q: true`, `lambda_job: 0.1`) |

`noplanQ` failed in an informative way: its plan collapsed to "scout" for every agent within 0.4 M steps (entropy
0.007), because with no TD path and no `L_job` the remaining plan losses are best satisfied by one constant job
(Research log §17). So `noplanQ` tests "v4 without a working plan", and `auxQ` adds back the training signal only.

**T6.4a. Same 6 seeds (1001-1011), all seeds kept, Welch vs `+v4A_std`.**

| Rank | Run | What the action sees | Reward | Delivered | vs `+v4A_std` |
|---|---|---|---|---|---|
| 1 | `+v4A_std` | h, plan z, decoded target τ | 143.2 ± 10.3 | 19.8 | |
| 2 | `+AQMIX_memComm` | h, own map, shared map and teammate tokens (no plan) | 124.0 ± 7.2 | 15.2 | −19.2 (p = 0.005) |
| 3 | `tr_A_v4_auxQ` | h only (plan trained through an auxiliary critic) | 117.4 ± 3.7 | 14.8 | −25.8 (p = 0.001) |
| 4 | `tr_A_v4_noplanQ` | h only (plan collapsed) | 114.7 ± 21.4 | 14.1 | −28.6 (p = 0.021) |
| 5 | `+AQMIX_std` | own local view | 109.2 ± 12.0 | 14.0 | −34.0 (p < 0.001) |

Source: `ablations/v4/auxQ/data/auxq_compare_S5.txt`, section "Same 6 seeds" (`noplanQ` also in
`ablations/v4/noplanQ/data/noplanq_compare_S5.txt`, was `results_v4/noplanq_compare_S5.txt`). On all seeds (Welch vs
the 12 v4 seeds): `auxQ` −16.6 (p = 0.003), `noplanQ` −19.4 (p = 0.083); `auxQ` vs `noplanQ` +2.8 (p = 0.767) (same
file, sections "All seeds" and "Welch vs tr_A_v4_noplanQ"). `noplanQ` seed 1011 scored 75.3; with it removed the arm
is 122.5 ± 10.5, −15.7 (p = 0.028).

**T6.4b. Test-time plan knockouts on trained v4, paired over the same 6 checkpoints.**

| Rank | Knockout | What the Q-head gets | Change | p |
|---|---|---|---|---|
| 1 | z uniform | plan vector = 1/m (also in the GRU input) | −0.1 | 0.702 |
| 2 | τ = 0 | decoded target features zeroed | −4.9 | 0.034 |
| 3 | both | both | −5.2 | 0.040 |

Source: `results/2026-12-10_plan_knockout/data/knockout_summary.txt` (was
`r_evals/plan_knockout_20261210/knockout_summary.txt`), section `v4_std`.

**What it tells us.** The plan matters, and it matters **as an input while the policy learns**, not as a training
signal and not much at test time. Three facts combine:
1. Without a plan that reaches the action, v4 falls 26-29 points on the same seeds, to the level of the A-QMIX memory
   baselines. The loss is largest in deliveries (14.1-14.8 against 19.8 per episode), with fewer catches as well
   (3.8-3.9 against 4.9) and more breaches (2.0-2.2 against 1.3) (same file).
2. Restoring the plan's training signal (`L_job` through an auxiliary critic that shapes the shared encoder and GRU)
   recovers nothing: `auxQ` equals `noplanQ` (+2.8, p = 0.767). This answered open problem 1 (Research log §21).
3. A trained v4 keeps about 96 % of its reward without the plan vector and without the target features (−5.2 of
   143.2); what it does use is τ, the decoded target, not the job vector z.

The reading consistent with all three facts (an interpretation; no arm tests it directly) is that the decoded targets
act as a **scaffold**: during training they point each agent at a concrete, non-conflicting target (v4's hand-coded
matching, Part 4.4), so the TD signal is collected on sensible behaviour; the encoder and GRU then absorb that
behaviour, and the trained core depends on the input only a little (−5.2 at test time). This is why
v4.2 kept v4's explicit jobs and decoding (Research log §16.4, §23).

---

### 6.5 v4: observation radius

**The arms.** Mode A, the radius of the visibility disc changed for training and testing (`--obs-radius`, launch
commands in each run's `launch.json`): 0.2 L (1.30 m), 0.5 L (3.25 m) and `inf` (every entity visible), against the
standard 0.1 L (0.65 m). The map, the messages and everything else are unchanged.

**T6.5a. Seeds 1001 / 1005 / 1007, Welch vs `tr_A_v4` (0.1 L) on the same seeds.**

| Rank | Run | Radius | Reward | Caught / breaches | Collected | vs `tr_A_v4` |
|---|---|---|---|---|---|---|
| 1 | `tr_A_v4_obs02` | 0.2 L | 156.6 ± 1.3 | 6.3 / 0.5 | 22.5 | +8.3 (p = 0.071) |
| 2 | `tr_A_v4` | 0.1 L | 148.4 ± 4.3 | 5.2 / 1.1 | 22.4 | |
| 3 | `tr_A_v4_obs05` | 0.5 L | 144.2 ± 6.9 | 5.8 / 0.7 | 21.1 | −4.2 (p = 0.431) |
| 4 | `tr_A_v4_obsinf` | full view | 116.9 ± 19.3 | 4.3 / 1.6 | 18.2 | −31.4 (p = 0.100) |

Source: `ablations/v4/_tables/data/obs_compare_S5.txt` (was `results_v4/obs_compare_S5.txt`).

**12 seeds.** `+v4A_obs02` scores 154.8 ± 3.2 against `+v4A_std` 134.1 ± 14.7, +20.7 (Welch, p = 0.0004)
(`FINDINGS.txt` item 6; the run is listed in `results/2026-12-06_seeds12/data/`, was `results_v4/+v4A_obs02`).

**T6.5b. Several invaders (evaluation sets `S5_inv2`, `S5_inv3`; trained with 1), seeds 1001 / 1005 / 1007.**

| Rank (S5_inv3) | Run | 1 invader | 2 invaders | 3 invaders | Defence success at 3 |
|---|---|---|---|---|---|
| 1 | `tr_A_v4_obs02` | 156.6 | 171.4 | 183.2 | 89 % |
| 2 | `tr_A_v4` | 148.4 | 155.9 | 161.7 | 77 % |
| 3 | `tr_A_v4_obs05` | 144.2 | 145.0 | 141.6 | 75 % |
| 4 | `tr_A_v4_obsinf` | 116.9 | 113.1 | 107.9 | 56 % |

Source: `ablations/v4/_tables/data/obs_invaders_S5.txt` (was `results_v4/obs_invaders_S5.txt`). Against the
same-radius baselines on `S5_inv3`: `tr_AQMIX_obs02` 172.8, −10.3 (p = 0.019) and `tr_COPA_obs02` 171.5, −11.7
(p = 0.161), Welch vs `tr_A_v4_obs02` 183.2 (`results/2026-12-03_evals/data/4_obs02_vs_baselines_S5_inv3/tier_list.txt`,
was `r_evals/evals_20261203/4_obs02_vs_baselines_S5_inv3/tier_list.txt`).

**What it tells us.** Perception is the largest lever measured on v4: doubling the radius adds 20.7 points on 12 seeds
and shrinks the seed spread from ± 14.7 to ± 3.2, and the gain is in defence (breaches 0.5 against 1.1 per episode on
3 seeds; 0.5 against 1.5 on 12 seeds, `ablations/v4.2/obs02/data/v42_obs02_compare_S5.txt`, section "All seeds"),
because the invader is seen earlier and the interception starts sooner (Part 3.3). The effect is **not monotone**: 0.5
L is no better than 0.1 L, and the full view is the worst arm (−31.4 on 3 seeds, one seed at 98.6), with the most
breaches, and it degrades further as invaders are added. Why more information hurts has **not been diagnosed**. A
plausible but untested cause is that v4's machinery (the encoder's attention, the map and the jobs) was designed and
tuned for a sparse local view, and that with every entity visible the policy has more inputs to learn to ignore within
the same 7.5 M steps. With the larger radius the gap to the baselines also remains on 3 invaders: at 0.2 L v4 beats
A-QMIX trained at the same radius (p = 0.019) and is ahead of COPA, not significantly (p = 0.161). The interesting
quantity for DyCon, the gap to A-QMIX as a function of the radius (Research log §14.3), is only measured on `S5_inv3`
so far.

---

### 6.6 v4: frozen schedules

**The arm.** The exploration ε and the role temperature T_r normally decay over the whole 7.5 M steps, so the network
never trains at its final settings before the end. `--freeze-schedules-at 5000000` ends both schedules at 5 M and keeps
them there for the last 2.5 M steps (`dycon/config.py:303-305`; Research log §14.2 for the hypothesis).

**T6.6. Seeds 1001 / 1005 / 1007, Welch vs the unfrozen run of the same mode and seeds.**

| Rank | Run | Mode | Reward | Caught / breaches | vs unfrozen |
|---|---|---|---|---|---|
| 1 | `tr_A_v4` | A | 148.4 ± 4.3 | 5.2 / 1.1 | |
| 2 | `tr_A_v4_frz5` | A | 128.9 ± 12.9 | 3.9 / 2.0 | −19.5 (p = 0.108) |
| 1 | `tr_Bego_v4_frz5` | B + ego | 120.4 ± 1.9 | 3.3 / 2.5 | +7.2 (p = 0.048) |
| 2 | `tr_Bego_v4` | B + ego | 113.1 ± 3.5 | 3.3 / 2.5 | |

Source: `ablations/v4/_tables/data/mem_compare_S5.txt`, both sections (mode A and mode B ranked separately).

**What it tells us.** The freeze has opposite signs in the two modes, and neither is solid: −19.5 in mode A is not
significant, and +7.2 in mode B is a single p = 0.048 on 3 seeds. In mode A the loss is in defence (catches 3.9 against
5.2), as if the policy stopped exploring the coordinated interceptions too early. In mode B, where the catch is limited
by the sensing delay (Research log §9.3), more steps at the final ε helped collection (19.8 against 18.5), not defence
(catches and breaches unchanged). The decision rule of Research log §14.2 (keep the freeze only if it beats the unfrozen
run of the same method by more than the seed noise, "≈ 10 with 3 seeds") is met in neither mode: mode A loses, and
mode B gains 7.2. The default stays unfrozen.

---

### 6.7 v4 mode B: sensor shape and range

**The arms.** In mode B each agent senses through a forward cone (heading = velocity) with detection noise and a 1-2
step delay; ego-frame inputs (Part 3.10). The standard cone is 120° × 1.126 m, chosen to have the same area as the
mode-A disc (Research log §9.1). The sweep (user specification, 2026-12-01) asks two questions:
- **Set x, same area, different shape:** 30° × 2.252 m, 60° × 1.592 m, 90° × 1.300 m.
- **Set y, 120° with a longer range:** 2.0 m and 3.25 m.

Flags: `--obs-mode B --ego --fov-deg <deg> --fov-range-m <m>` (each run's `launch.json`).

**T6.7a. Seeds 1001 / 1005 / 1007, Welch vs `tr_Bego_v4` (120° × 1.126 m) on the same seeds.**

| Rank | Run | Cone | Reward | Caught / breaches | Collected | vs `tr_Bego_v4` |
|---|---|---|---|---|---|---|
| 1 | `tr_Bego_v4_c120r325` | 120° × 3.25 m | 135.9 ± 6.4 | 4.9 / 1.4 | 20.8 | +22.8 (p = 0.011) |
| 2 | `tr_Bego_v4_c120r2` | 120° × 2.0 m | 133.8 ± 3.0 | 4.3 / 1.8 | 21.1 | +20.6 (p = 0.002) |
| 3 | `tr_Bego_v4_c60` | 60° × 1.592 m | 115.6 ± 2.0 | 3.2 / 2.6 | 19.3 | +2.4 (p = 0.364) |
| 4 | `tr_Bego_v4_c90` | 90° × 1.300 m | 114.3 ± 3.8 | 3.2 / 2.6 | 19.0 | +1.2 (p = 0.704) |
| 5 | `tr_Bego_v4` | 120° × 1.126 m | 113.1 ± 3.5 | 3.3 / 2.5 | 18.5 | |
| 6 | `tr_Bego_v4_c30` | 30° × 2.252 m | 111.1 ± 2.3 | 2.9 / 2.7 | 18.7 | −2.0 (p = 0.455) |

Source: `ablations/v4/_tables/data/obs_compare_S5.txt`, section "Mode B + ego cone".

**T6.7b. The mode itself and the version, Welch.**

| Rank | Comparison | Reward | Difference | p | Source |
|---|---|---|---|---|---|
| 1 | `+v4A_std` (mode A, 12 seeds) | 134.1 ± 14.7 | | | `v4abl_compare_S5.txt` |
| 2 | `+v4B_std` (mode B, 12 seeds) | 116.9 ± 3.0 | −17.1 | 0.002 | same ("All seeds"); same 6 seeds −27.5 (p = 0.001) |
| – | `tr_Bego3` (v2 mode B) vs `tr_Bego_v4`, seeds 1001 / 1005 / 1007 | 122.3 ± 4.1 vs 113.1 ± 3.5 | +9.2 | 0.043 | `mem_compare_S5.txt`, mode-B section |

**What it tells us.** At equal sensing area the shape of the cone does not matter: the four same-area cones lie within
4.5 points of each other (111.1 to 115.6) and none differs from the standard one. Only more range helps, and a lot: a
2 m cone adds 20.6 points (p = 0.002) and a 3.25 m cone 22.8 (p = 0.011); most of the gain is already there at 2 m.
The gain is spread over defence (catches 4.3-4.9 against 3.3) and collection (20.8-21.1 against 18.5), so seeing
farther ahead along the path is what counts. Even the 3.25 m cone (135.9) stays below mode A at 0.2 L (156.6 on the
same seeds, T6.5a), although it reaches much farther (3.25 m against 1.30 m): in mode B the 1-2 step delay and the
noise limit the catch once the invader is seen (measured on the pre-v4 DyCon: only 55 % of sensed invaders were
caught, against 79 % in mode A, because the reported position lags by about the catch distance; Research log §9.3), so
range cannot fully buy back what the delay costs. Mode B is also the regime where v4 is worse than the older v2 (+9.2
for v2, p = 0.043): v4 acts on decoded targets from its map, and mode-B map entries are stale by construction (their
position is from detection time, `docs/CHANGELOG.md:1278`). Finally, mode B is very consistent across seeds (± 3.0 on
12 seeds against ± 14.7 in mode A).

---

### 6.8 A-QMIX: memory and communication arms (the "fair baselines")

**The question.** Is v4's gain over A-QMIX due to its plan and consensus, or only to the memory and shared information
that stock A-QMIX lacks? The A-QMIX network gets v4's memory and information as **extra observation tokens**, in the
same paradigm (independent Q-values, the A-QMIX mixer, TD only, no plan, no consensus, no jobs). It must be trained in
the DyCon learner, because stock A-QMIX starts every replayed window from h = 0 (a one-step memory), while the DyCon
learner stores the carried state at the window start and replays it (Research log §4.4). Agent:
`dycon4/aqmix_comm.py`; configs `dycon4/config/aq_*.yaml`, `aqf_*.yaml`.

| Arm | Carried GRU | Own map tokens | Shared map + teammate tokens (radio, K = 3) | Mask |
|---|---|---|---|---|
| `AQ_gru` | yes | | | local |
| `AQ_mem` | yes | yes | | local |
| `AQ_comm` (= `+AQMIX_memComm` at 12 seeds, same `aq_comm.yaml` in its `launch.json`) | yes | yes | yes | local |
| `AQF_mem` | yes | yes | | global (A-QMIX-full) |
| `AQF_comm` | yes | yes | yes | global |

**T6.8. Five seeds (1001-1009), Welch vs stock A-QMIX retrained (`tr_AQMIX2`) on the same seeds.** v4 and the
A-QMIX-full references are included for scale.

| Rank | Run | Reward | Caught / breaches | Collected | vs `tr_AQMIX2` |
|---|---|---|---|---|---|
| 1 | `tr_AQF_mem` (4 seeds) | 177.8 ± 7.3 | 5.6 / 0.7 | 20.9 | +66.5 (p < 0.001) |
| 2 | `tr_AQF_comm` | 166.5 ± 15.3 | 5.6 / 0.7 | 19.2 | +55.2 (p < 0.001) |
| 3 | `tr_AQF2` (stock A-QMIX-full) | 148.5 ± 31.8 | 4.5 / 1.5 | 19.0 | +37.2 (p = 0.057) |
| 4 | `tr_A_v4` (reference) | 142.5 ± 11.4 | 4.9 / 1.3 | 21.6 | +31.2 (p = 0.003) |
| 5 | `tr_AQ_comm` | 123.8 ± 8.0 | 4.2 / 1.8 | 16.8 | +12.5 (p = 0.097) |
| 6 | `tr_AQ_mem` | 122.9 ± 22.5 | 4.2 / 1.8 | 16.3 | +11.6 (p = 0.348) |
| 7 | `tr_AQMIX2` (stock A-QMIX) | 111.3 ± 12.2 | 4.1 / 2.0 | 15.8 | |
| 8 | `tr_AQ_gru` | 109.1 ± 5.1 | 3.9 / 2.1 | 15.6 | −2.2 (p = 0.725) |

Source: `ablations/A-QMIX/_tables/data/fair_compare_S5.txt` (was `results_v4/fair_compare_S5.txt`), section "vs stock
A-QMIX". `tr_AQF_mem` seed 1003 is excluded: it collapsed (S5 29.6 against 168-185 for the other seeds; user decision
2026-11-30, same file). Run folders: `ablations/A-QMIX/<arm>/data/` (was `results_v4/tr_<arm>`).

**12 seeds.** `+AQMIX_memComm` 125.3 ± 6.7 against stock `+AQMIX_std` 113.0 ± 13.0: +12.3 (Welch, p = 0.010). v4
against it: +8.8 (p = 0.079) on all seeds, +10.8 (p = 0.022) with outliers removed, +19.2 (p = 0.005) on the same 6
seeds (`ablations/v4/auxQ/data/auxq_compare_S5.txt`, sections "All seeds, Welch vs +AQMIX_memComm", "Outliers removed"
and "Same 6 seeds").

**Robustness to the radio at test time** (change of the S5 reward, 5 seeds;
`ablations/A-QMIX/_tables/data/fair_robustness_S5.txt`, was `results_v4/fair_robustness_S5.txt`; no p-values printed):

| Run | Packet loss 0.9 | No messages (K = 0) |
|---|---|---|
| `tr_AQF_comm` | +2.0 | −0.3 |
| `tr_A_v4` | −2.7 | −6.2 |
| `tr_AQ_comm` | −6.9 | −19.0 |

**What it tells us.** The carried GRU by itself adds nothing to A-QMIX (−2.2): memory is useful only together with
something worth remembering, the map (+11.6) and the shared map with teammate tokens (+12.5, and +12.3 with p = 0.010
on 12 seeds). v4 stays above this "same information, no plan" baseline by about 9 to 19 points depending on the seeds
(significant on the same 6 seeds and after trimming, not on all 12), so v4's plan layer adds something on top of the
information it carries; §6.4 says what (the decoded targets as a training scaffold). The radio table shows a second
benefit of the plan: `AQ_comm` reads the teammates' tokens directly and loses 19.0 points without messages, while v4
loses 6.2. v4's Q-head reads no teammate token; the messages reach it only indirectly, through the merged map, the
plan and the decoded target, so a missing message degrades an input the agent can still fill from its own map instead
of removing one. With the global view the picture changes completely: A-QMIX-full plus memory and the own map
(`AQF_mem`, 177.8 on 4 seeds) has the highest S5 reward of any run in this part, above COPA (168.2 on 3 seeds in the
same file), and the radio adds nothing to it (`AQF_comm` 166.5; its knockouts are ≈ 0). With full observation there is
nothing left to communicate; what helps is remembering the global state across steps.

---

### 6.9 Pre-v4 ablations (v1.5 / v2, archived)

These are the ablations that led from v1.5 to v2 and then to v4 (Research log §10.2, §14.4; `docs/V2_STATUS.md` §1).
They used DyCon's latent roles (m = 3) and an 8-number summary ψ read by the Q-head. Their runs move to
`archive/pre-v4/data/` (was `results/`).

**T6.9. Mode A, Welch (3 seeds 1001-1005 unless stated).**

| Rank | Run | What is removed | Reward | Test |
|---|---|---|---|---|
| 1 | v2 = `tr_A_abl_noplan` (3 seeds; 5 seeds: 126.2 ± 10.1) | the sharp plan losses `L_div`, `L_cap` | 129.0 ± 13.2 | vs v1.5: +2.1 (p = 0.81) |
| 2 | v1.5 = `tr_A2` | nothing | 126.9 ± 4.3 | |
| 3 | `tr_A_abl_K0` | all messages (K = 0 in training) | 116.5 ± 3.4 | v1.5 vs it: +10.4 (p = 0.034) |
| 4 | `tr_A_abl_noread` | the Q-head reading the received ψ | 111.3 ± 2.3 | vs v1.5: −15.6 (p = 0.012) |
| ref. | v1 = `tr_A_old1` (no plan losses, no ψ read) | — | 117.7 ± 5.3 | none printed |
| ref. | A-QMIX `tr_AQMIX1` (5 seeds) | — | 111.3 ± 12.2 | v1.5 vs it: +15.6 (p = 0.045); `tr_A_abl_K0` vs it: +5.2 (p = 0.41) |

Sources: `docs/V2_STATUS.md` §1 (tables and statistics); per-run means in
`archive/pre-v4/data/aggregate_final_eval_S5_best.csv` (was `results/aggregate_final_eval_S5_best.csv`). The ψ of
these versions is `W_ψ e_i`, 8 numbers (`dycon/config/dycon.yaml:306`, Research log §7.2).

**T6.9b. Dependence on the radio at test time, across versions** (change of the S5 reward of the same checkpoints;
smallest loss without messages first; no p-values printed).

| Rank | Run | Version, mode | No messages (`K0`) | Packet loss 0.9 | No averaging (`eps0`) |
|---|---|---|---|---|---|
| 1 | `tr_Bego_v4` | v4, B | −5.5 (5 seeds) | −0.4 | −0.9 |
| 2 | `tr_A_v4` | v4, A | −6.2 (5) | −2.7 | −2.5 |
| 3 | `tr_A2` | v1.5, A | −7.2 (3) | −2.4 | −0.4 |
| 4 | `tr_A_abl_noplan` | v2, A | −36.0 (5) | −4.3 | −3.8 |
| 5 | `tr_Bego3` | v2, B | −39.0 (5) | −3.3 | −3.4 |

Source: `ablations/v4/_tables/data/robustness_S5.txt` (was `results_v4/robustness_S5.txt`). Per seed, v2 mode A loses
15.7 / 34.2 / 89.4 / 20.3 / 20.5 without messages (`ablations/A-QMIX/_tables/data/fair_robustness_S5.txt`); on seed
1005 it falls to 31.2 (`docs/V2_STATUS.md` §1).

**What it tells us.** In v1.5 all of DyCon's gain came from **communicating observation summaries**, not from the plan:
the plan rows stayed uniform, cutting the messages in training cost 10.4 points (p = 0.034), and cutting only the ψ read
made the model the worst arm (p = 0.012). Removing the sharp plan losses (v2) let the plan carry roles, but the reward
did not change. This is the evidence that motivated v4's design: give the plan an explicit meaning (named jobs, decoded
targets) and share an explicit map instead of a learned 8-number summary. §6.2 then shows the same pattern one level up
in v4: information flows matter, the agreement step matters little.

T6.9b adds a robustness argument for that redesign. Once v2's plan carried roles, the policy leaned on the messages to
the point of fragility: without them it lost 36-39 points, and one seed fell to 31.2. v4, whose plan is decoded into
targets from a map the agent keeps itself, loses 5.5-6.2. The likely reason is structural: v2's Q-head reads the
teammates' ψ and a plan formed in the consensus rounds, both carried by the radio, so a silent radio moves its inputs
to values it never met in training (where packet loss was at most 0.3); in v4 an agent without messages still has its
own map, its own sightings and its own job decoding, and only the teammates' contributions go missing. The test was
done on the checkpoints, not by training, so it measures dependence, not what the version could learn without a radio
(that is the trained `K0` arm of T6.2b).

---

### 6.10 v4.2: the consensus questions

**The arms (campaign 2026-12-17, 6 seeds each, paired against `tr_A_v42`).** v4.2 (Part 4.5) replaces v4's averaged
plan by claim tables fused by maximum certainty in 3 fixed rounds, with a learned response Δ_self in round 1 and the
teammates' claims read by the Q-head through a context attention `ctx`. Two channels therefore carry information
between v4.2 agents in every round: the **claims** (who intends which job) and the **map** (home, the 6 resources and
the invader, each with presence, position and age; Part 3.9), both inside the same message, together with the sender's
own position and held colour (ψ). `noCons` and `noMap` each cut one of the two.

| Arm | What changes | Config | Status |
|---|---|---|---|
| `noCons` | no claim exchange: received claims are zeroed before the fusion (`dycon42/agent.py:261-262`). Kept: the own predictions of the teammates still fill their columns (`agent.py:231`, independent of `exchange_claims`), and maps are still merged (`agent.py:279-281`) | `dycon42/config/v42_noCons.yaml` (`v42.exchange_claims: false`) | done |
| `lmerge` | the map merge is learned (`dycon42/lmerge.py`): a softmax over the own entry and each direct sender's entry with score `−age/0.5 + f(features)`, `f` initialised at zero (so it starts as a soft "freshest wins"), trained by `L_map` against the true map (λ = 0.1) | `dycon42/config/v42_lmerge.yaml` (`map_merge: learned`) | done |
| `noMap` (campaign; **no map sharing**) | claims on, **map merge off** (`v4.share_map: false`, the merge is skipped at `dycon42/agent.py:279`): each agent keeps only its own sightings; messages, ψ and the claim exchange unchanged; the opposite of `noCons`. Not to be confused with the chain's `noMapMem` (no map **memory**, §6.15) | `dycon42/config/v42_noMap.yaml` **in the live tree only** (user, 2026-12-18; untracked there, not in this tree) | **training**: started 2026-12-18 08:52 JST; at 14:52 JST seeds 1001 / 1003 / 1005 had finished training, seeds 1007 / 1009 / 1011 were at 22-23 % (61.2 % of the arm's steps); no S5 evaluation yet. Logs: `ablations/v4.2/noMap/data/chain_v42_noMap.log` and `ablations/v4.2/_tables/data/chain_20261217.log` (were `results_v42/…`). **Update, 20:12 JST: done.** "ALL SEEDS TRAINED tr_A_v42_noMap Fri Dec 18 18:41:48", "EVALUATIONS DONE … 18:59:58" (`chain_v42_noMap.log:8256-8257`); result in T6.10 |
| `K5` | 5 rounds (fuse / respond × 3 / announce) instead of 3 | `dycon42/config/v42_K5.yaml` | **queued**: "waiting for the training lock" since 08:52 JST (`ablations/v4.2/K5/data/chain_v42_K5.log`, was `results_v42/chain_v42_K5.log`). **Done** (2026-12-23): result in T6.10 |

**T6.10. Same 6 seeds (1001-1011), all seeds kept.**

| Rank | Run | Reward | Caught / breaches | Collected / delivered | Paired vs `tr_A_v42` | Welch vs `tr_A_v42` | Outliers removed |
|---|---|---|---|---|---|---|---|
| 1 | `tr_A_v42_noCons` | 152.6 ± 9.8 | 5.4 / 1.0 | 23.0 / 20.8 | +1.9 (sd 11.3, p = 0.698) | +1.9 (p = 0.694) | 155.8 ± 6.5 |
| 2 | `tr_A_v42` | 150.7 ± 6.0 | 5.1 / 1.2 | 22.9 / 20.9 | | | 152.5 ± 4.6 |
| 3 | `tr_A_v42_K5` (added 2026-12-23) | 150.4 ± 8.0 | 5.5 / 1.0 | 22.5 / 20.5 | −0.3 (sd 10.7, p = 0.949) | −0.3 (p = 0.944) | 153.3 ± 4.1 |
| 4 | `tr_A_v42_lmerge` | 144.5 ± 4.6 | 5.1 / 1.2 | 21.9 / 19.9 | −6.2 (sd 8.7, p = 0.139) | −6.2 (p = 0.072) | 146.2 ± 2.0 |
| 5 | `+v4A_std` (v4, same seeds) | 143.2 ± 10.3 | 4.9 / 1.3 | 21.7 / 19.8 | −7.5 (sd 13.4, p = 0.230) | −7.5 (p = 0.162) | |
| 6 | `tr_A_v42_noMap` (no map sharing; finished 18:59 JST, was "training (3 of 6 seeds done)" at 15:03) | 138.1 ± 10.4 | 4.9 / 1.4 | 21.1 / 19.1 | −12.6 (sd 14.0, p = 0.077) | −12.6 (p = 0.033) | 135.3 ± 8.8 (seed 1011 removed) |

Sources: `ablations/v4.2/noCons/data/v42_noCons_paired.txt` and `v42_noCons_compare_S5.txt` (was `results_v42/…`);
`ablations/v4.2/lmerge/data/v42_lmerge_paired.txt` and `v42_lmerge_compare_S5.txt` (was `results_v42/…`; new path by
the script rule, the files postdate the dry run); `ablations/v4.2/_reference/data/v42_vs_v4_paired.txt` (was
`results_v42/v42_vs_v4_paired.txt`). Per seed, `noCons` minus v4.2: +17.2, −8.9, +13.1, −10.0, −2.9, +3.0; `lmerge`
minus v4.2: +6.2, −18.6, −6.6, −1.1, −12.6, −4.8 (lower on 5 of 6 seeds).
`noMap` (added 2026-12-18, 20:12 JST): `ablations/v4.2/noMap/data/v42_noMap_paired.txt`, `v42_noMap_compare_S5.txt`
and `v42_noMap_outliers.txt` (by rule, `reorganize_20261217.py:76`; were `results_v42/…`, written 18:59-19:00 JST).
Per seed, `noMap` minus v4.2: +8.9, −24.1, −15.1, −16.9, −27.6, −1.1 (lower on 5 of 6 seeds). The outlier rule
removed seed 1011 (152.0, farthest from the median 132.85). Against v4 on the same 6 seeds: −5.1 (Welch, p = 0.412);
against v4's 12 seeds: +4.0 (p = 0.514) (`v42_noMap_compare_S5.txt`).

**What it tells us.** As in v4 (§6.2), switching off the agreement step costs nothing measurable: v4.2 without any
claim exchange scores 152.6, and its per-seed differences change sign from seed to seed (sd 11.3), the signature of
noise. Even without the exchange it is 18.6 points above v4's 12 seeds (Welch, p = 0.006,
`v42_noCons_compare_S5.txt`), so v4.2's gain over v4 does **not** come from exchanging claims. Two cautions limit this
reading. First, the arm removes only the **received** claims: each agent still predicts its teammates' jobs with
`pi_pred` and reads those predictions through `ctx`, so teammate-intention information is not removed, only its
exchange (`docs/ABLATION_PLAN_LEARNING_LAYERS.md` §3.5). Second, a 6-seed arm detects only losses above about 12
points at this sd (§6.1). The learned map merge is worse, not better, than the fixed rule (−6.2, lower on 5 of 6
seeds, not significant). A likely reason (not tested): the fixed "freshest wins" rule is already close to the right
answer for a map whose entries carry their age and are exact in mode A, so the learned merge (which starts as a soft
version of the same rule, `dycon42/lmerge.py:5`, :29-30) has little to gain and adds a loss term (`lambda_map: 0.1`,
`dycon42/config/v42_lmerge.yaml:15`). The rule stays. `noMap` (sharing off) will say whether the shared map, rather
than the claims, carries v4.2's information between agents; at test time on v4 the analogue cost only −0.5 (T6.2c),
but a test-time knockout cannot show what the policy would have learned without the shared map, which is what a
training arm measures. If `noMap` loses clearly while `noCons` lost nothing, the information that matters travels in
the map; if both lose nothing, the agents of v4.2 at 0.1 L act mostly on what they see and predict themselves.

**What `noMap` says (added 2026-12-18, 20:12 JST).** Without map sharing v4.2 drops to 138.1, −12.6 below v4.2 on the
same 6 seeds and lower on 5 of 6 of them. The two tests disagree: Welch gives p = 0.033 (significant), the paired
t-test gives p = 0.077 (not significant; the chain's rule, "WORSE only if the difference is negative and p < 0.05",
uses the paired test and wrote "DECISION NOT_WORSE"). Why they disagree: the paired test uses the spread of the
per-seed differences (sd 14.0), which is larger than either arm's own spread here, because seed 1001 goes the other
way (+8.9) and seed 1011 is almost equal (−1.1). So the reading is **suggestive, not established**: the map sharing
is the more likely carrier of v4.2's information between agents, in line with the first branch of the reading
above (noMap loses, noCons lost nothing), but on 6 seeds this is not significant by the paired test. Without the
shared map v4.2 is no longer distinguishable from v4 (−5.1 on the same seeds, p = 0.412). More seeds of `noMap`
would settle it.

**Note on the campaign log.** Two copies of the campaign chain were restarted on 2026-12-18 at 08:52
(`docs/ABLATION_PLAN_LEARNING_LAYERS.md` §5.2); the second copy wrote "FAILED: arm tr_A_v42_noMap" because it found the
first copy's run incomplete. That line is not a training failure: the log records at 09:59:45 that the duplicate chain
and its `K5` wait were stopped and that `noMap` trains (`ablations/v4.2/_tables/data/chain_20261217.log`).

---

### 6.11 v4.2: observation radius 0.2 L

**T6.11. Same 6 seeds (1001-1011), all seeds kept.**

| Rank | Run | Reward | Caught / breaches | Paired vs `tr_A_v42_obs02` | Welch vs `tr_A_v42` (0.1 L) |
|---|---|---|---|---|---|
| 1 | `tr_A_v42_obs02` (v4.2, 0.2 L) | 155.8 ± 3.4 | 6.2 / 0.5 | | +5.0 (p = 0.110) |
| 2 | `+v4A_obs02` (v4, 0.2 L, same seeds) | 155.3 ± 3.9 | 6.2 / 0.5 | −0.5 (sd 6.0, p = 0.853) | |
| 3 | `tr_A_v42` (v4.2, 0.1 L) | 150.7 ± 6.0 | 5.1 / 1.2 | −5.0 (sd 7.3, p = 0.153) | |

Sources: `ablations/v4.2/obs02/data/v42_obs02_paired.txt` (both paired tests; there written as v4.2 r0.2 minus the
other arm, +0.5 and +5.0) and `v42_obs02_compare_S5.txt` (was `results_v42/…`).

**What it tells us.** At 0.2 L v4.2 and v4 are equal (+0.5, p = 0.853; per-seed differences of both signs, sd 6.0),
and the larger radius gives v4.2 only +5.0 (not significant), against +20.7 for v4 (§6.5). The gain of the radius is
again in defence (breaches 1.2 → 0.5 per episode for v4.2, the same 0.5 as v4 at 0.2 L). The two facts fit together:
with a radius of 1.3 m each agent sees most of what matters for its own job, so how the team coordinates has little
left to decide; v4.2's advantage over v4 appears only at 0.1 L, where agents must rely on what others saw or intend
(+7.5, p = 0.230 on 6 seeds; +10.6, p = 0.023 paired on 12 seeds, Part 5.3). The radius thus measures the **value of
the coordination scheme as a function of blindness**, the quantity Research log §14.3 asked for: here, the difference
between two schemes vanishes once the view doubles.

---

### 6.12 v4.2: explicit or latent jobs (archived arm)

**The arm.** `tr_A_v42_latent` (called "DyCon v6" before the rename of 2026-12-15, Research log §23) is the same claim
consensus with **latent** jobs: the five job slots have no fixed meaning and are decoded into targets as in v5 FL
(Part 4.7), instead of v4's five named jobs and hand-coded decoding. It was stopped after 3 seeds by its homogeneity
gate (same-target pairs had to stay at or below 0.25; Research log §21, problem 3). It also differs from v4.2 in a second way: it used dynamic rounds (an agent
sends only when its claim row changed, `dycon42/config/defaults.yaml:12-14`; cap K = 6; about 3.5 rounds per step,
Research log §23.2), while v4.2 uses 3 fixed rounds. The run's own configuration says so
(`archive/v5/data/tr_A_v42_latent/dycon/seed1001/live/effective_config.yaml`: `fixed_rounds: false`, `K: 6`; was
`results_v42/tr_A_v42_latent/…`). The archived config file `archive/v5/v42_latent.yaml` (was
`dycon42/config/v42_latent.yaml`) was edited to fixed rounds afterwards and does not describe the run.

**T6.12. Seeds 1001 / 1003 / 1005.**

| Rank | Run | Reward | Per seed | Defence success | Collected / delivered | Same-target pairs (free agents) |
|---|---|---|---|---|---|---|
| 1 | v4.2 (`tr_A_v42`, these 3 seeds) | 148.7 | 141.9 / 154.5 / 149.8 | 84.4 % | 22.2 / 20.2 | 0.32 (6 seeds) |
| 2 | v4 (`+v4A_std`, these 3 seeds) | 139.3 | 143.4 / 123.1 / 151.3 | 75.4 % | 21.3 / 19.4 | 0.18 (12 seeds) |
| 3 | v4.2 latent (`tr_A_v42_latent`) | 132.9 ± 10.5 | 136.6 / 141.1 / 121.0 | 68.0 % | 21.0 / 19.1 | 0.48 |

Sources: Research log §23.2 (the 3-seed table) and §23.4 (same-target pairs); per seed
`archive/v5/data/v42_latent_compare_S5.txt` (was `results_v42/v42_latent_compare_S5.txt`) and
`ablations/v4.2/_reference/data/v42_vs_v4_paired.txt`; gate `archive/v5/data/gate_3seeds.txt` (was
`results_v42/gate_3seeds.txt`: "GATE FAILED: mean target_pair_same = 0.466 over 3 seeds, threshold 0.25"). No test
against v4.2 on these seeds is printed in any file; against v4's 12 seeds the latent arm is −1.2 (Welch, p = 0.881,
`v42_latent_compare_S5.txt`, section "All seeds").

**What it tells us.** The latent version is below v4.2 on each of the three seeds and below v4 on two of them, and its
free agents head for the same target in almost half of the pairs (0.48, against 0.18 for v4). The split of that number
matters for the mechanism: 0.26 are pairs heading **home** and 0.19 pairs on a **resource**, against 0.17 on a
resource for v4 (Research log §23.4). So the latent agents do not mainly fight over the same resource; more of them sit
on the default target (home) together, i.e. fewer agents are given useful work. This is the v5 pattern again (Research
log §16.4: v5's task-agnostic targets were homogeneous, FL 0.62 and EB 0.53, against v4's 0.18): when nothing forces
the job slots to mean different things, a consensus over latent labels can agree perfectly on labels that do not
divide the work. Together with §6.4 it is the second piece of evidence that v4's **explicit** job layer (named jobs,
availability mask, hand-coded matching) is what matters structurally. Two cautions: 3 seeds and no test against v4.2,
and the arm also changed the round schedule, so "explicit jobs matter" rests on the direction of the effect on every
seed and on the homogeneity gate, not on a p-value.

---

### 6.13 v4.2: the coefficient arms (`job`, `pred`, `int` × 0 / 0.2 / 0.3)

**The arms.** v4.2 trains its claim layers with three auxiliary losses, each with weight 0.1
(`dycon42/config/defaults.yaml:17-19`):
- `L_job`: cross-entropy of the own proposal and of the response towards the critic's job preference
  π* = softmax(V(t | ctx)/β) (`dycon42/agent.py:400-405`);
- `L_pred`: cross-entropy of the prediction of teammate j towards π*_j, on pairs that heard each other directly
  (`agent.py:406-410`);
- `L_int`: the own claim's decoded entry against the map slot actually reached 12 steps later (`agent.py:413-424`).

Each arm sets one weight to 0, 0.2 or 0.3 and keeps the other two at 0.1
(`dycon42/config/arms/v42_{job,pred,int}{0,2,3}.yaml`), 6 seeds, paired against `tr_A_v42`. They run in block 4 of the
live tree's `archive/scripts/chain_20261217.sh`, in the order job0, job2, job3, pred0, pred2, pred3, int0, int2, int3, after
`noMap` and `K5`.

**Status: all nine done** (campaign finished 2026-12-23, 04:09 JST).

| Arm | Question | Status |
|---|---|---|
| `job0` / `job2` / `job3` | Must the claim be taught by the critic, and is 0.1 too weak? Note: with `job0` the proposal is still trained by `L_int`, whose likelihood is computed from `l_final = l_self + Δ` (`agent.py:420`); the fusion adds no gradient, because the certainty is computed from detached logits (`agent.py:220`). A fully untrained proposal needs `job0` and `int0` together | done |
| `pred0` / `pred2` / `pred3` | Does a trained teammate predictor beat an untrained one? `pred0` keeps `pi_pred` active with its random initialisation; it is not the same as removing the predictions (`noPred`, §6.15) | done |
| `int0` / `int2` / `int3` | Does it help that claims match where the agent really goes? Teammates read the claims through `ctx`, and a dishonest claim misleads them | done |

**T6.13. The nine loss-weight arms, same 6 seeds (1001-1011), all seeds kept (added 2026-12-23).** The last column is the
paired p after a Holm correction over the nine arms.

| Rank | Run | Weight changed | Reward | Paired vs `tr_A_v42` | Welch vs `tr_A_v42` | Paired p, Holm (9) |
|---|---|---|---|---|---|---|
| 1 | `tr_A_v42` | none (all 0.1) | 150.7 ± 6.0 | | | |
| 2 | `tr_A_v42_job2` | λ_job = 0.2 | 149.3 ± 9.7 | −1.4 (sd 10.0, p = 0.747) | −1.4 (p = 0.771) | 1.00 |
| 3 | `tr_A_v42_int2` | λ_int = 0.2 | 148.6 ± 11.1 | −2.2 (sd 12.9, p = 0.696) | −2.2 (p = 0.684) | 1.00 |
| 4 | `tr_A_v42_job3` | λ_job = 0.3 | 148.3 ± 12.3 | −2.4 (sd 15.9, p = 0.723) | −2.4 (p = 0.675) | 1.00 |
| 5 | `tr_A_v42_pred2` | λ_pred = 0.2 | 145.6 ± 13.6 | −5.1 (sd 15.9, p = 0.467) | −5.1 (p = 0.427) | 1.00 |
| 6 | `tr_A_v42_pred0` | λ_pred = 0 | 145.5 ± 8.1 | −5.2 (sd 10.3, p = 0.267) | −5.2 (p = 0.235) | 1.00 |
| 7 | `tr_A_v42_job0` | λ_job = 0 | 141.1 ± 14.4 | −9.7 (sd 13.7, p = 0.144) | −9.7 (p = 0.175) | 1.00 |
| 8 | `tr_A_v42_pred3` | λ_pred = 0.3 | 140.9 ± 10.8 | −9.9 (sd 14.3, p = 0.151) | −9.9 (p = 0.087) | 1.00 |
| 9 | `tr_A_v42_int3` | λ_int = 0.3 | 136.0 ± 14.0 | −14.7 (sd 13.8, p = 0.048) | −14.7 (p = 0.051) | 0.38 |
| 10 | `tr_A_v42_int0` | λ_int = 0 | 135.7 ± 15.6 | −15.0 (sd 12.7, p = 0.034) | −15.0 (p = 0.067) | 0.31 |

Sources: `ablations/v4.2/<arm>/data/v42_<arm>_paired.txt` and `results/2026-12-17_campaign/data/campaign_20261217_summary.txt`. Per seed, `int0` minus v4.2: −13.0, +4.0, −29.9, −17.4, −6.7, −27.1;
`int3` minus v4.2: −21.6, −25.6, −10.4, +8.6, −10.1, −29.1 (each lower on 5 of 6 seeds).

**What it tells us.**
- **No arm beats the default, and none is significantly worse once the nine tests are counted.** Taken alone, `int0`
  (p = 0.034) and `int3` (p = 0.048) pass p < 0.05, and the chain's rule prints WORSE for both. But nine tests at 0.05
  give about 0.45 such results by chance, and after the Holm correction the two p-values are 0.31 and 0.38.
- **The intent loss arms cannot be interpreted.** `int0` and `int3` are the two largest losses (about −15) and 0.2 costs nothing
  (−2.2), but the labels of this loss miss 98 to 99 % of the pick-ups and about 96 % of the robot-steps have none (problem 31). So
  the arms changed the weight of a loss that hardly says what the robot reached. Against the 12 seeds of v4.2 the differences
  shrink to −8.9 and −8.6 (n.s.); `noMap` to −6.6 and v4.3 to −5.0 (n.s.). v4.5 gets correct labels.
- **The critic's job loss is not essential on its own.** `job0` keeps 141.1 (−9.7, n.s.): the claims do not collapse as v4's
  plan did (§6.4), as expected while `L_int` still trains the proposal. `job0` and `int0` together were not tried.
- **The predictor's loss does not show a benefit.** Untrained predictions (`pred0`) cost −5.2, more weight costs more
  (`pred3` −9.9), nothing is significant.
- **Resolution.** With paired sds of 10 to 16, 6 seeds detect only differences of about 11 to 17 points, so "equal" here
  means "not shown to differ".

---

### 6.14 Status of the v4 ablations repeated on v4.2 (Research log §23.7)

| # | Test | v4 result (this part) | v4.2 status |
|---|---|---|---|
| 1 | 12 seeds | — (v4's own 12 seeds: 134.1 ± 14.7) | done: `+v42A` 144.6 ± 10.2, paired +10.6 (sd 13.9, p = 0.023) (Part 5.3; `results/2026-12-16_v42-seeds12/data/v42_12_vs_v4_paired.txt`, was `results_v42/v42_12_vs_v4_paired.txt`) |
| 2 | Radius 0.2 L | +20.7, p = 0.0004 (§6.5) | done: equal to v4 at 0.2 L (§6.11) |
| 3 | Radius 0.5 L / full view | −4.2 / −31.4, n.s. (§6.5) | not started |
| 4 | No consensus | −4.1, n.s. (§6.2) | done: +1.9, n.s. (§6.10) |
| 5 | Number of rounds K | K = 0: −9.6, n.s. (§6.2) | `K5` done: −0.3, n.s. (§6.10); K ∈ {0, 1, 2} not scheduled |
| 6 | Consensus timing | `c4` −0.9, `cevent` −2.6, n.s. (§6.2) | not started |
| 7 | Memory | `gru5` −25.0 (p = 0.008); `gru73` / `gru37` n.s. (§6.3) | not repeated as such; instead the chain removes each memory entirely: `noGRU`, `noMapMem`, `noMem` (§6.15). The campaign's `noMap` (map **sharing** off, training, §6.10) is a communication arm, not a memory arm (done 18:59 JST: −12.6, paired p = 0.077) |
| 8 | Frozen schedules | −19.5, n.s. (§6.6) | not started |
| 9 | Plan as an input | `noplanQ` −28.6, `auxQ` −25.8 (§6.4) | `noCtxQ` in the chain (§6.15); "L_pred off" is the campaign's `pred0` (§6.13) |
| 10 | Mode B and sensor sweep | §6.7 | not started |
| 11-12 | Test-time robustness and knockouts | §6.2, §6.4 | part of the paper campaign of 2027-01 (bad radio) |
| 13 | Generalisation sets (S3, S4, D3to5, D5to3, Dvar, S5_inv2, S5_inv3) | Part 5.6 | S3, S4, S5_inv2, S5_inv3 done (Part 5.6); D3to5, D5to3, Dvar in the paper campaign of 2027-01 |
| 14 | Same-radius baselines | `tr_COPA_obs02`, `tr_AQMIX_obs02` (3 seeds, T6.5b) | the baseline runs exist; `v42_obs02_compare_S5.txt` does not include them, so v4.2 at 0.2 L has not been compared with them yet |
| 15 | Strategy matrix / homogeneity | v4 same-target pairs 0.18 (§6.12) | done: 0.32, on a resource 0.29 against v4's 0.17 (Research log §23.4) |
| — | Learned map merge (v4.2 only) | — | done: −6.2, n.s. (§6.10) |
| — | Latent instead of explicit jobs (v4.2 only) | — | done, archived: 132.9 on 3 seeds, gate failed (§6.12) |
| — | Loss weights `job` / `pred` / `int` (v4.2 only) | — | done: nothing beats 0.1; λ_int 0 and 0.3 cost about 15 points, not significant after correction (§6.13) |
| — | Map sharing off (v4.2 only, user 2026-12-18) | test-time `nomap` −0.5, n.s. (T6.2c) | training (§6.10). Update 20:12 JST: done, −12.6 paired (p = 0.077), Welch p = 0.033, lower on 5 of 6 seeds (§6.10; `ablations/v4.2/noMap/data/v42_noMap_paired.txt` (by rule; was `results_v42/v42_noMap_paired.txt`)) |

---

### 6.15 The ablation chain: the learned layers of v4.2, v4.3 and v4.4 (finished 2026-12-27)

**T6.15. Results, S5, the same 6 seeds (1001-1011), all kept.** Paired differences against `tr_A_v42` (sd in brackets); p: paired,
alone / after a Holm correction over the 10 arms. "Conflict": share of comparisons in which two neighbours hold different jobs
for the same agent (`M3_conflict_rate`).

| Rank | Run | What is removed or replaced | Reward | Difference | 95 % interval | p / Holm | Conflict |
|---|---|---|---|---|---|---|---|
| 1 | `tr_A_v42` (reference) | – | 150.7 ± 6.0 |  |  |  | 0.262 |
| 2 | `tr_A_v42_flatCert` | certainty: every claim p = 1 | 148.2 ± 11.1 | −2.6 (15.2) | [−18.6, 13.4] | 0.70 / 1 | 0.341 |
| 3 | `tr_A_v42_noPred` | predictions of the teammates | 147.7 ± 10.7 | −3.1 (13.5) | [−17.2, 11.1] | 0.60 / 1 | 0.220 |
| 4 | `tr_A_v42_noMem` | GRU memory and map memory | 146.2 ± 14.4 | −4.6 (13.3) | [−18.5, 9.4] | 0.44 / 1 | 0.047 |
| 5 | `tr_A_v42_noGRU` | GRU memory | 146.1 ± 10.3 | −4.7 (11.3) | [−16.5, 7.2] | 0.36 / 1 | 0.244 |
| 6 | `tr_A_v42_noMapMem` | map memory | 144.5 ± 14.1 | −6.2 (13.9) | [−20.8, 8.4] | 0.32 / 1 | 0.043 |
| 7 | `+v4A_std` (v4, same seeds) |  | 143.2 ± 10.3 | −7.5 (13.4) |  | 0.23 / – | 0.127 |
| 8 | `tr_A_v42_noCtxQ` | teammates' claims in the Q-head | 142.5 ± 14.6 | −8.2 (16.4) | [−25.4, 8.9] | 0.27 / 1 | 0.227 |
| 9 | `tr_A_v43` | learned response → fixed rule | 139.6 ± 12.6 | −11.1 (12.8) | [−24.5, 2.3] | 0.086 / 0.60 | 0.263 |
| 10 | `tr_A_v44_rule` | map messages → observations, new encoder input, fixed rule | 128.4 ± 2.8 | **−22.3** (4.9) | [−27.5, −17.2] | 0.0001 / 0.0009 | 0.249 |
| 11 | `tr_A_v44_learned` | map messages → observations, new encoder input | 127.7 ± 3.4 | **−23.0** (4.3) | [−27.6, −18.5] | < 0.0001 / 0.0005 | 0.153 |
| 12 | `tr_A_v42_vdn` | A-QMIX mixer → plain sum | 121.8 ± 11.6 | **−29.0** (7.7) | [−37.0, −20.9] | 0.0003 / 0.0020 | 0.239 |

Sources: `results/2026-12-23_ablation-chain/data/ablations_20261217_summary.txt`, `ablations/v4.2/<arm>/data/v42_<arm>_paired.txt`,
`ablations/v4.3/_reference/data/v43_paired.txt`, `ablations/v4.4/<arm>/data/v44_<arm>_paired.txt`; conflicts from each run's
`episodes.csv`.

**What it tells us.**
1. **The mixer is essential.** With a plain sum of the agents' values instead of the state-conditioned A-QMIX mixer, v4.2 loses 29
   points and is level with A-QMIX with memory and radio (121.8 against 124.0 on the same 6 seeds). The plain sum also lacks the mixer's
   state offset, so the arm removes two things. The mixer is used in training only, so it costs nothing at execution.
2. **None of the parts that make v4.2 a consensus method has a measurable effect alone:** certainty −2.6, predictions −3.1, claims in
   the Q-head −8.2, and from the campaign the claim exchange +1.9 and more rounds −0.3 (Part 6.10). `noCons` and `noPred` leave
   each other's information in place; both together are not tested.
3. **The memories are not measurable either, and they do not back each other up:** removing both costs −4.6, one alone −4.7 or −6.2.
   v4's `gru5` (−25.0, 3 seeds) does not carry over to v4.2.
4. **What is shared matters more.** v4.4 changes the map messages and the encoder input and loses 22 to 23 points; `noMap` loses 12.6
   (Part 6.10, not significant). Part 4.10 says why the cause inside v4.4 is not yet separated.
5. **v4.3 stays open:** lower on 5 of 6 seeds, but not significant.

**Limits.**
- The intervals of the non-significant arms reach −17 to −25 points: "not shown to matter", not "shown not to matter".
- **The reference seeds are favourable.** `tr_A_v42` averages 150.7 on these 6 seeds, `+v42A` 144.6 on 12. Against the 12-seed mean
  the first seven arms lie between −5.0 and +3.5 (Welch p ≥ 0.41); v4.4 (−16) and `vdn` (−23) stay clearly lower (p ≤ 0.003).
- **Seed 1011** carries much of the small losses: v4.2 has 153.1 there, the arms `noGRU`, `noMapMem`, `noMem`, `noPred` and `noCtxQ`
  116 to 132. Without it `noPred` is at +1.7 and `noGRU` at −0.5.
- Every arm, v4.2 included, trains with the two defects found by the reviews: an agent's own skills do not reach its own decision
  (Part 7.3.8), and the labels of `L_int` miss almost all pick-ups (`_review/2026-12-23_strictness-3-top-journal.md`, M4).

**The design of the chain, as planned.** The text below was written before the runs.

**Why.** §6.10 removes the main reason the claim exchange was built: without it v4.2 loses nothing measurable. If the
exchange is not what helps, the gain must come from another learned part (the proposals, the teammate predictions, the
certainty, the context attention, the auxiliary losses, the mixer), or from the memories. The chain
`scripts/chain_ablations_20261217.sh` takes away **one** part per arm and keeps everything else equal (6 seeds
1001-1011, 7.5 M steps, mode A at 0.1 L, S5 `best_val`, paired test against `tr_A_v42` on the same seeds, 1 outlier
removed for the trimmed table). It starts after campaign 2026-12-17 ends, through
`archive/scripts/after_campaign_20261217.sh`. The full design, the expected effects, the code locations, the ETA and the list
of further arms are in **`docs/ABLATION_PLAN_LEARNING_LAYERS.md`**; this table summarises it.

| Order | Arm (tag) | Layer removed or replaced | Config | Question | What the v4 evidence predicts |
|---|---|---|---|---|---|
| 1 | v4.3 (`tr_A_v43`) | the learned response Δ_self → a fixed max rule over whole claim tables, freshness first (key `(−age, p, claimant priority, claimant index, job)`), with an agreement theorem (Part 4.6) | `dycon43/config/v43.yaml` | Is a learned response needed, or does a rule with a proof do as well? | ≈ v4.2, given `noCons` (§6.10) |
| 2 | `tr_A_v42_noGRU` | GRU memory: `h` zeroed every step (the cell stays, as a gated feed-forward layer) | `dycon42/config/v42_noGRU.yaml` (`v4.gru_reset_every: 1`) | Do the map and the claim table replace the learned memory? | a loss, if v4's `gru5` (−25.0) carries over |
| 3 | `tr_A_v42_noMapMem` (renamed from `noMap` on 2026-12-18) | map **memory**: lifetimes 0 (`ttl_resource`, `ttl_invader`, `ttl_absent` = 0; only this step's sightings and this step's merged messages; home stays known) | `dycon42/config/v42_noMapMem.yaml` | Does v4.2 need the rule-based memory? | a loss; v4's `mapS` −17.7, n.s. |
| 4 | `tr_A_v42_noMem` | both memories (`noGRU` + `noMapMem`) | `dycon42/config/v42_noMem.yaml` | A memoryless v4.2 "like standard COPA" (user); the claim table with ages, the previous action and job are still carried | at least the larger of 2 and 3 |
| 5 | `tr_A_v42_noPred` | teammate predictions: only the own proposal is valid in round 0 | `dycon42/config/v42_noPred.yaml` (`predict_teammates: false`) | Do the predictions and directives help, or inject wrong claims? Together with `noCons` it bounds the value of teammate-intention information | open |
| 6 | `tr_A_v42_flatCert` | learned certainty → p = 1 (freshness, then priority, decide the fusion) | `dycon42/config/v42_flatCert.yaml` (`certainty: flat`) | Does the max fusion use real information in the confidence? Also decides whether v4.3 should keep p | open |
| 7 | `tr_A_v42_noCtxQ` | `ctx` zeroed in the Q-head and in π* | `dycon42/config/v42_noCtxQ.yaml` (`q_reads_ctx: false`) | Does the value need the teammates' intentions? Research log §23.7 test 9 | a loss if v4's plan-input result (§6.4) carries over; possibly smaller, because the claims keep their own losses |
| 8 | `tr_A_v42_vdn` | A-QMIX mixer → VDN sum (training only) | `dycon42/config/v42_vdn.yaml` (`model.mixer: vdn`) | Does the gain need state-conditioned credit assignment? | no v4 evidence |

**The two fusion orders, exactly.** The v4.3 arm is only interpretable if the two rules are stated precisely:
- **v4.2** (`dycon42/belief.py:39-60`, function `fuse`): first, a claim is dropped if the **same claimant** has a
  fresher claim among the candidates (smaller age, or equal age and newer version; lines 49-53); then the winner is
  the claim with the largest score `p · γ^age + TIE · priority`, γ = `gamma_age` = 0.9 (line 54;
  `dycon42/config/defaults.yaml:15`). Freshness is thus decisive only within one claimant; across claimants an old but
  certain claim can beat a fresh, uncertain one.
- **v4.3** (`dycon43/consensus.py:40-43`, function `order_keys`; user decision 2026-12-18): the lexicographic key
  `(−age, p, claimant priority, claimant index, job)`, larger wins, **freshness first** and over every claimant; no age
  discount in the rounds (γ acts only in round 0, when the held claims are fused with the new proposals,
  `dycon43/config/v43.yaml:7-8`). The key contains every field of a claim, so it is a total order and the max over
  it is associative, commutative and idempotent; that is what the agreement theorem in the module docstring needs
  (every agent of a connected component of diameter ≤ K = 3 ends with the same table, under a fixed undirected graph
  without delay; tests `dycon43/tests/test_v43.py`).
- **Why freshness first** (`dycon43/consensus.py:17-22`): under the first v4.3 key, ordered by `p · γ^age`, teammates
  relayed an agent's own **old** claim back to it (for example an explored job, claimed with p = 1, one step old:
  score 0.9), and it beat the agent's fresh round-0 proposal whenever that had p < 0.9, so the agent committed to a job
  it no longer proposed. With freshness first a claim made in this step beats every older claim about the same agent
(in the rounds; round 0 still uses v4.2's rule, Part 7.4 item 1).

Caveats from the plan document that apply before the chain is read:
- **v4.3 changes three things at once** (the plan's first count, "two", left out the third; Part 7.4 item 4): it
  removes Δ_self, it replaces v4.2's order (above) by the freshness-first
  order, with every one of the 3 rounds a fuse round (no respond round), and `L_job` acts on the round-0 proposal only
  (v4.2 averages it over `l_self` and `l_final`, `dycon42/agent.py:403`; v4.3 sets `l_final = l_self`,
  `dycon43/agent.py:13-14`, `:90`). A difference between v4.3 and v4.2 can only
  be blamed on Δ_self with an extra `noDelta` arm (Δ ≡ 0, v4.2's order kept; plan §3.7, §7 item 1), which is worth
  running only if v4.3 ≠ v4.2.
- **The tag clash is fixed.** The tag `tr_A_v42_noMap` was used by two different arms: the campaign's `noMap` (map
  **sharing** off, §6.10) and the chain's arm 3 (map **memory** off). The reorganisation would have put both into
  `ablations/v4.2/noMap/data/` and the chain would have skipped its arm as "already trained". On 2026-12-18 this
  branch's arm was renamed `noMapMem` (config `dycon42/config/v42_noMapMem.yaml`, `ARMS` in
  `scripts/chain_ablations_20261217.sh:22`, results `ablations/v4.2/noMapMem/data`); the name `noMap` now belongs only
  to the campaign's arm (plan §5.1).
- **Duplicate campaign chain** (plan §5.2): two copies of `chain_20261217.sh` were running on 2026-12-18 morning, and
  the copy finishing first could have written the campaign's done marker early, which would stop
  `after_campaign_20261217.sh` before the chain. The campaign log records at 09:59:45 JST that the duplicate and its
  `K5` wait were stopped (§6.10, note on the campaign log), and on 2026-12-18 at 14:53 JST `ps` showed a single
  `bash archive/scripts/chain_20261217.sh` process (PID 3735575).
- **Power.** Each arm has 6 seeds; with the paired sd seen so far, only losses of about 9-14 points can reach
  p < 0.05 (§6.1). An arm that loses 5-9 points on most seeds should be repeated on 12 seeds before a decision (plan
  §1.1). Plan §4 also recommends measuring same-target pairs (`dycon42/homogeneity.py`) for `noPred`, `flatCert`,
  `noCtxQ` and v4.3, because these arms may change how the work is divided without a reward change visible at n = 6.

**When.** The chain is started by `archive/scripts/after_campaign_20261217.sh` once the campaign is committed and pushed,
`reorg-v43` is merged, the results are reorganised and the unit tests pass. Estimated (not measured) in plan §6: start
about 2026-12-23 00:00 to 19:30 JST, 10.4-11.9 h per arm, 83.5-95.4 h for the 8 arms, end about 2026-12-26 10:30 to
2026-12-27 18:00 JST. Results: `results/2026-12-23_ablation-chain/data/ablations_20261217_summary.txt` (tier list of every arm, Welch vs `tr_A_v42` on
the same 6 seeds, and the paired lines), and per arm `ablations/v4.2/<arm>/data` (`ablations/v4.3/_reference/data` for
v4.3).

**Further arms, not in the chain** (plan §7, with the reason each waits): `noDelta`; `noCons_noPred` (does any
teammate-intention information matter? read `noCons` and `noPred` first); `noCtx` (ctx removed also from Δ_self) and
`ctxMean` (mean instead of attention), only if `noCtxQ` shows that ctx matters; `piSelfFrozen` (= `job0` + `int0`) and
`piSelfRule` (a hand-written proposal rule); `noAux` (all three λ = 0) and `auxNoGrad`, after the 9 λ arms; a `beta`
sweep; `iql` (no mixer) after `vdn`; `encFrozen` / `encNoMHA`; test-time knockouts on `tr_A_v42` (claims uniform, ctx
zeroed, no fusion; evaluation only, Research log §23.7 test 12); a `gamma_age` sweep.

---

### 6.16 What the ablations say together

Ranked by the size of the largest effect on reward, with the strength of the evidence (an effect from 3 seeds or
without a test ranks by size here, but the "Evidence" column says how far to trust it):

| Rank | Lever | Largest measured effect | Evidence | Section |
|---|---|---|---|---|
| 0 | State-conditioned mixer in training (added 2026-12-27) | v4.2 with a plain sum: −29.0 (6 seeds, every seed lower) | strong (p = 0.0003, Holm 0.002) | §6.15 |
| 0b | Map messages and encoder input, changed together (v4.4, added 2026-12-27) | −22.3 / −23.0 (6 seeds, every seed lower) | strong (Holm p < 0.001); the cause inside v4.4 is open | §6.15, §4.10 |
| 1 | Observation (more area, global view) | mode A 0.2 L +20.7 (12 seeds); mode B 2 m cone +20.6; global view + memory +66.5 for A-QMIX | strong (p ≤ 0.002) | §6.5, §6.7, §6.8 |
| 2 | Decoded targets as an input while learning | `noplanQ` −28.6, `auxQ` −25.8 (same 6 seeds) | strong (p = 0.021, 0.001) | §6.4 |
| 3 | Short-window learned memory | `gru5` −25.0 (3 seeds, every seed lower) | moderate (p = 0.008, 3 seeds) | §6.3 |
| 4 | Explicit instead of latent jobs (v4.2) | latent 16 points below v4.2 (3 seeds, every seed lower), homogeneity gate failed | weak (no test, 3 seeds) | §6.12 |
| 5 | Shared map for v4.2, trained without it (`noMap`, added 20:12 JST) | −12.6 (6 seeds, lower on 5 of 6) | suggestive (paired p = 0.077, Welch p = 0.033) | §6.10 |
| 6 | Shared map and teammate tokens for A-QMIX | +12.3 (12 seeds) | strong (p = 0.010) | §6.8 |
| 7 | Messages at all (v1.5, v4 test time) | v1.5 trained without: −10.4; v4 knockout: −6.2; v2 knockout −36.0 (fragility, not value) | moderate (p = 0.034, 0.0067) | §6.9, §6.2 |
| 8 | Agreement step (averaging, claim exchange, timing, learned map merge) | within 6.2 points on the largest seed sets (v4 `noCons` −4.1 on 12 seeds; `c4`, `cevent` vs 12 v4 seeds; v4.2 `noCons` +1.9, `lmerge` −6.2 paired on 6); the first 5-seed `eps0` −13.9 | none significant on all seeds (smallest p = 0.072, `lmerge` Welch) | §6.2, §6.10 |
| 9 | Loss weights of the claims (added 2026-12-23) | λ_int = 0: −15.0, λ_int = 0.3: −14.7 (6 seeds each) | weak: p = 0.034 / 0.048 alone, 0.31 / 0.38 corrected for nine arms | §6.13 |
| 10 | Number of rounds, 5 instead of 3 (added 2026-12-23) | −0.3 (6 seeds) | none (p = 0.949) | §6.10 |
| 11 | v4.2's memories, predictions, certainty and claims in the Q-head, one at a time (added 2026-12-27) | −2.6 to −8.2 (6 seeds each) | none significant (p ≥ 0.27) | §6.15 |
| 12 | Fixed rule instead of the learned response (v4.3, added 2026-12-27) | −11.1 (6 seeds, lower on 5) | not significant (p = 0.086) | §6.15 |
| — | Update, 20:12 JST | `noMap` is done (rank 5 above); `K5` training since 19:00; the 9 loss-weight arms queued; the 8 chain arms planned (state of 2026-12-18; all campaign arms are done since 2026-12-23) | | §6.10 |

Across v1.5, v4 and v4.2 the same pattern repeats: what an agent **knows** (its view, its memory, the information its
teammates send) moves the reward by tens of points; whether the agents **agree** on a plan moves it by a few points at
most, within the noise of 6-12 seeds. The one structural element that clearly matters beyond information is v4's
explicit job layer with its decoded targets, and it matters as a training scaffold (§6.4) and as the thing that
divides the work (§6.12). This is why the next step removes learned parts rather than adding them: v4.3 replaces the
learned response by a rule with a proof, and the chain of §6.15 asks of each remaining learned layer whether it earns
its place.

Two limits of this summary. First, "the agreement step matters little" is a statement about **reward at these team
sizes, radii and seed counts**: no 6-seed arm detects a loss below about 9-14 points (§6.1). Second, agreement has effects
that the reward hides: the exchange lowers the job-conflict rate (v4.2 0.262 against 0.478 without it, 6 seeds; v4 0.119 against
0.425, 12 seeds) without raising the reward. Conflicts on *targets* are not in `episodes.csv`; `dycon42/homogeneity.py`
measures them. Third, the largest single effects (radius, global view) are properties of the task's information
structure, not of any method; they bound how much any coordination scheme can add, and §6.11 shows the gap between v4
and v4.2 closing as the view grows.

---

## Part 7. Open problems and next steps

This part collects every open problem of the project, says how far each one has got, and lists what comes next.
Sources:
- the problem lists of the Research log: §14 (investigation leads of 2026-11-24), §21 (open problems, 2026-12-11 to
  2026-12-15), §23.4 and §23.6 (v4.2 reading), §23.7 (v4 ablations repeated on v4.2);
- the points that Parts 1-6 mark as open;
- the plan `docs/ABLATION_PLAN_LEARNING_LAYERS.md` (2026-12-18).

**Status words.** **open**: not answered, and work is planned or possible. **answered**: a result file settles it
(the answer can be "no effect detectable"). **partly answered**: part of the question is settled. **postponed**: the
user deferred it. **kept open on purpose**: the user decided to keep it as evidence (Research log §16.4). **frozen /
failed**: the line of work is stopped and kept as a record. **superseded**: a later design removed the question.

**Status time.** 2026-12-18, 15:03 JST (last lines of `results_v42/chain_v42_noMap.log` in the live tree; new place
`ablations/v4.2/noMap/data/chain_v42_noMap.log`, by rule `ARM`, `scripts/oneoff/reorganize_20261217.py:76`).
**Updated at 20:12 JST** for two facts: `noMap` finished at 18:59 (result in §7.1 item 1, §7.3.1) and `K5` trains
since 19:00 (`ablations/v4.2/K5/data/chain_v42_K5.log`, was `results_v42/chain_v42_K5.log`).

### 7.1 The short version

Three questions decide where the project goes next. Everything else is either answered or a matter of coverage.

1. **Where does v4.2's gain over v4 come from?** v4.2 is about 10 points above v4 at radius 0.1 L (paired +10.6,
   p = 0.023 on 12 seeds). But v4.2 without any claim exchange is not worse (`noCons` +1.9, p = 0.698). So the gain is
   not the exchange of claims. The candidates are the map sharing (arm `noMap`, done, see the updates), the learned proposals
   and predictions, the critic's context, the auxiliary losses and the mixer. The ablation chain tests these one by
   one (§7.3.1, §7.7.3).
   Update, 20:12 JST: `noMap` has finished. Without map sharing v4.2 scores 138.1 against 150.7, paired −12.6
   (sd 14.0, p = 0.077), Welch p = 0.033, lower on 5 of 6 seeds (`ablations/v4.2/noMap/data/v42_noMap_paired.txt` (by rule; was `results_v42/v42_noMap_paired.txt`)). The shared map is therefore the
   leading candidate, but not yet established: the paired test is not significant on 6 seeds.
   Update, 2026-12-23: more rounds (`K5` −0.3) and other loss weights (Part 6.13) do not explain the gain either. `noMap` was
   one of 13 campaign arms tested against the same reference, and none of the 13 is significant after a Holm correction
   (`noMap` 0.85), so 12 seeds of `noMap` are needed to settle it.
   Update, 2026-12-27: the ablation chain (Part 6.15) shows no measurable effect of the memories, the predictions, the certainty or
   the claims in the Q-head. The mixer is essential (−29.0), but v4 and A-QMIX use the same one, so it does not explain the gain
   over v4. The shared map remains the leading candidate.
2. **Does the agreement need to be learned, or even to exist?** In v4 (averaging off) and in v4.2 (exchange off),
   removing the agreement costs nothing that 6-12 seeds can detect. v4.3 replaces the learned response with a
   fixed rule that has a proof. It is the first test of a *fixed* agreement against a *learned* one (§7.3.2, §7.4).
3. **Why do v4.2's free agents share resource targets more often than v4's (0.29 against 0.17), while v4.2 scores
   higher?** Neither the cause nor a test exists yet (§7.3.3).

Every other open item is coverage: settings that no current model has been evaluated on (dynamic teams, mode B for
v4.2, several invaders in the map), environment requests (non-penetrable agents), and tunables that were never varied
(§7.5).

### 7.2 Register: every problem from the Research log, with its status

The rows follow the order of the Research log. "Now in" points to the part that carries the current evidence.

| # | Problem (source) | Status | Evidence | Now in |
|---|---|---|---|---|
| 1 | More seeds: the seed std dominated every 3-seed comparison (Research log §14.1) | **answered** | the 12-seed campaign; all-12-seed results are the main numbers, trimmed ones a sensitivity check (Research log §15). Seed counts needed per comparison: Research log §14.1, §16.2 | Part 5.1, 5.11 |
| 2 | Frozen schedules: ε and T_r end at 5 M (Research log §14.2) | **answered: keep unfrozen** | mode A `tr_A_v4_frz5` −19.5 (p = 0.108); mode B +7.2 (p = 0.048), 3 seeds each. The decision rule of §14.2 is met in neither mode. `ablations/v4/_tables/data/mem_compare_S5.txt` (was `results_v4/mem_compare_S5.txt`) | Part 6.6 |
| 3 | Larger observation area (Research log §14.3) | **answered** | v4 at 0.2 L +20.7 (Welch p < 0.001, 12 v 12). The DyCon − A-QMIX gap shrinks with the radius, so DyCon mainly makes up for blindness (Part 5.4). 0.5 L and the full view are **not** better (§7.3.7) | Part 5.4, 6.5 |
| 4 | Isolating the consensus: K = 0, no ψ read, no plan losses (Research log §14.4) | **answered for v1.5/v2 and v4; not established** | v1.5: messages matter (K0 −10.4, p = 0.034), the ψ read matters (−15.6, p = 0.012), plan losses do not (+2.1). v4: averaging off −4.1 (p = 0.45, 12 seeds) | Part 6.2, 6.9 |
| 5 | Invader information in ψ; in mode B, the invader's stale position (Research log §14.5) | **superseded in mode A; open in mode B** | v4's map has an invader slot that is dead-reckoned towards home one step per step (`dycon4/tasks.py:127-129`). A mode-B sighting is stored at its reported position with its track age and is not advanced by that age (`dycon4/tasks.py:136-141`, reading of the code) | §7.5 |
| 6 | Uniform plan rows in the "new training" (Research log §0 finding 2, §10.4) | **superseded** | v2 (sharp plan losses off) let the plan carry roles; v4 gave the plan explicit meaning (named jobs, decoded targets) | Part 6.9, 4.4 |
| 7 | The information gap to COPA (Research log §0 finding 3, §10.5) | **open** | COPA is still first: v4.2 −20.3 (Welch p = 0.001, 12 v 12) | §7.3.5 |
| 8 | Problem 1: does the plan help training through *seeing the targets* or through `L_job`? (Research log §17, §18, §21) | **answered (2026-12-12): seeing the targets** | `tr_A_v4_auxQ` 117.4 ± 3.7 ≈ `tr_A_v4_noplanQ` 114.7 (p = 0.77); −16.6 against v4 (p = 0.003). `ablations/v4/auxQ/data/auxq_compare_S5.txt` (was `results_v4/auxq_compare_S5.txt`) | Part 6.4 |
| 9 | Problem 3: v5's targets are homogeneous (Research log §16.4, §21) | **kept open on purpose (user, 2026-12-11)**; mostly a measurement effect | v5 FL 0.62 and EB 0.53 same-target pairs against v4's 0.18 (p < 0.0001). But on resources FL is 0.15 against v4's 0.17; the difference is FL's "home" default (§7.3.4) | §7.3.4, Part 5.8 |
| 10 | K sweep of the consensus (Research log §21) | **open** | v4: only K = 0 (−9.6, n.s.). v4.2: `K5` −0.3, n.s. (2026-12-23); K ∈ {0, 1, 2} not scheduled | §7.3.6 |
| 11 | The v4 ablations repeated on v4.2, 15 tests (Research log §21, §23.7) | **closed** (user, 2027-01-01): the tests left over are dropped | done: 12 seeds, radius 0.2 L, noCons, lmerge, homogeneity. Training: noMap. Queued: K5, 9 coefficient arms. Not started: tests 3, 6, 8, 10-13 (table in §7.7.6). Update 20:12 JST: noMap done (−12.6, paired p = 0.077, Welch p = 0.033; §6.10); K5 training; 9 coefficient arms queued. Update 2026-12-23: K5 and the 9 coefficient arms done (Parts 6.10, 6.13) | Part 6.14 |
| 12 | v4.2: why free agents share resource targets more than in v4 (Research log §21, §23.4) | **open** | 0.29 against 0.17 on a resource; no test, cause not checked | §7.3.3 |
| 13 | Where v4.2's gain comes from: the critic's context, or more decisive job switching? (Research log §23.4) | **open, narrowed** | the claim exchange is ruled out as the main source (noCons +1.9) | §7.3.1 |
| 14 | v4.2's best checkpoints come late (7.0-7.5 M of 7.5 M), so longer training may help (Research log §23.6) | **open, not scheduled** | the best-policy steps in Research log §23.2 (3-seed table) | §7.7.7 |
| 15 | Magnet2: the learned field collapses flat (Research log §21) | **frozen** | cause found (the intent loss, §7.6); superseded by Mag3, which was stopped. Mag2 and Mag3 stay frozen (weekly report 2026-12-18) | §7.6 |
| 16 | DyCon_Umbra1 (Research log §20, §21) | **failed, deleted** | S5 23.5 ± 10.3; record in `docs/UMBRA_IMPLEMENTATION.md` §17 | §7.6 |
| 17 | Multi-invader map; mode B with several invaders (Research log §21) | **in work** (user, 2027-01-01): three invader slots for v4.5, v4.6 and A-QMIX with a map; mode B gets the code, no training | one invader slot (`dycon4/tasks.py:77-84`); mode B refuses `n_invaders > 1` (`dycon/env/dynamic_env.py:203-205`) | §7.5 |
| 18 | Agents are penetrable in training (Research log §21; user, 2026-12-12) | **in work** (user, 2027-01-01): a switch, off by default, used in tests only | soft MPE contact: `contact_force` 1e2, `contact_margin` 1e-3 (`copa/multiagent-particle-envs/multiagent/core.py:140-141`, `get_collision_force` at `:237`) | §7.5 |
| 19 | Test 15 of Research log §23.7: strategy matrix and homogeneity for v4.2, plus the same-resource-target diagnosis | **matrix and homogeneity done; diagnosis open** | `ablations/v4.2/_tables/data/v42_homogeneity.txt` (was `results_v42/v42_homogeneity.txt`) | §7.3.3 |

Items added by Parts 1-6 and by the plan document, not in the old lists:

| # | Problem (source) | Status | Now in |
|---|---|---|---|
| 20 | v4.3: a stale teammate claim can still beat the agent's fresh proposal in round 0 (Part 4.6) | **fixed 2026-12-18** (round 0 uses the freshness-first order; tested) | §7.4 |
| 21 | v4.3: in delayed episodes the rounds cannot change columns that already hold a fresh claim (Part 4.6, a reading of the code) | **measured 2026-12-27: agreement almost never holds with a delay** (98 % of the steps disagree; 9 % without delay) | §7.4 |
| 22 | v4.3's theorem covers the claim tables, not the maps or the decoded targets (Part 4.6) | **open** | §7.4 |
| 23 | v4.3 changes three things at once (response, fusion key, `L_job` target), so v4.3 − v4.2 is not a one-variable ablation (Part 1.7; plan §3.7) | **known limit**; v4.3 is −11.1 (p = 0.086), so `noDelta` is worth running only if v4.3 is pursued | §7.4, §7.7.4 |
| 24 | The unlimited view trains worse than 0.1 L (v4, −31.4 on 3 seeds) (Part 6.5) | **open, not diagnosed** | §7.3.7 |
| 25 | COPA at 0.2 L scored below its own 0.1 L seeds (Part 5.4) | **open, 3 seeds, not tested** | §7.3.7 |
| 26 | Mag1's 12-seed lead depends on its later batch of seeds (Part 5.11, caveat 3) | **open, unexplained**; the 12-seed number is not used as evidence | §7.3.7 |
| 27 | Dynamic team sets (D3to5, D5to3, Dvar) never evaluated; training never contains joins or leaves (Part 3.6, 5.6) | **open** | §7.5 |
| 28 | Tunables never ablated: α, ε_loc, τ_exp, γ_age, the scout radius, β, r_reach and others (Part 2.12) | **open, low priority** | §7.5 |
| 29 | Agreement-specific measures (target conflicts, `cons_disagree`) are not recorded for the ablation arms (Part 6.16; plan §4) | **partly answered**: the job-conflict rate is in every `episodes.csv` (T6.15); target conflicts are not measured | §7.7.3 |
| 30 | **An agent's own skills never reach its own decision** in v4.2, v4.3 and v4.4 (user, 2026-12-23; found by the reviews in `_review/`) | **open**: cause known, a one-setting fix exists, not trained; corrected in v4.5, v4.2 stays as it is (user, 2027-01-01) | §7.3.8 |
| 31 | **The labels of the intent loss `L_int` miss 98 to 99 % of the pick-ups** (reviews of 2026-12-23, M4; code checked): a resource moves elsewhere in the step in which it is taken, so the label never finds it (`dycon42/install.py:67-74`) | **open**, corrected in v4.5; the λ_int arms (Part 6.13) do not test what they were meant to test | Part 6.13 |
| 32 | v4.4 loses 22 to 23 points; messages or encoder? (Part 4.10) | **open**; needs v4.2 with map sharing and only the new encoder, not scheduled | Part 4.10 |
| 33 | Paper ladder: what do the robots send in the first communication step, before they have a map? (user, 2026-12-27; the A-QMIX radio arm sends the map, `dycon4/aqmix_comm.py`) | **decided** (2027-01-01): position, load and skills | Part 6.8 |
| 34 | Paper ladder: which hard-coded consensus stands before the learned one, v4.3's rule or v4's averaging? (user, 2026-12-27) | **decided** (2027-01-01): v4.5's exact solver with hand-written values; v4 and v4.3 stand in a second table with their old runs | Part 4.4, 4.6 |

### 7.3 Open scientific questions

#### 7.3.1 Where does v4.2's gain come from?

**What is known.**
- v4.2 beats v4 at radius 0.1 L: paired +10.6 (sd 13.9, p = 0.023, n = 12), 144.6 against 134.1
  (`results/2026-12-16_v42-seeds12/data/v42_12_vs_v4_paired.txt`, was `results_v42/v42_12_vs_v4_paired.txt`). Five
  of the 12 differences are above +14, and four are small negatives (−1.5, −1.5, −3.8, −3.1). The large ones fall
  mostly on v4's weak seeds (1003, 1013, 1017, 1023, where v4 scored 111.5 to 123.1). So the gain comes mostly from
  avoiding v4's bad seeds, not from a uniform shift.
- The gain disappears at 0.2 L: paired +0.5 (p = 0.853) (Part 6.11). It lives where agents depend on information
  from others.
- **Not from the claim exchange.** `tr_A_v42_noCons` (received claims zeroed) scores 152.6 ± 9.8 against v4.2's
  150.7 on the same 6 seeds, paired +1.9 (sd 11.3, p = 0.698). Without the exchange it is still +18.6 above v4's 12
  seeds (Welch p = 0.006) (`ablations/v4.2/noCons/data/v42_noCons_paired.txt` and `v42_noCons_compare_S5.txt`, was
  `results_v42/…`, by rule).
- **Not from more complementary targets.** v4.2's free agents share a resource target *more* often than v4's
  (§7.3.3).
- **Not from a better map merge.** The learned merge `lmerge` is 6.2 points lower than the fixed rule (paired
  p = 0.139, lower on 5 of 6 seeds) (`ablations/v4.2/lmerge/data/v42_lmerge_paired.txt`, was `results_v42/…`, by rule).
- **Probably from the shared map** (added 20:12 JST). `tr_A_v42_noMap` (maps not merged, claims still exchanged)
  scores 138.1 ± 10.4 against 150.7 on the same 6 seeds, paired −12.6 (sd 14.0, t = −2.22, p = 0.077), Welch −12.6
  (p = 0.033), lower on 5 of 6 seeds; trimmed 135.3 ± 8.8 (seed 1011 removed). Against v4 on the same 6 seeds it is
  −5.1 (Welch p = 0.412), so without the shared map v4.2's lead over v4 is gone (`ablations/v4.2/noMap/data/v42_noMap_paired.txt` (by rule; was `results_v42/v42_noMap_paired.txt`),
  `v42_noMap_compare_S5.txt`). Suggestive only: the paired test, which the chain's decision rule uses, is not
  significant ("DECISION NOT_WORSE").

**Why noCons does not settle the whole question.** noCons removes only the *received* claims. Each agent still
predicts its teammates' jobs with `pi_pred`, enters those predictions into its own table, and reads them through the
context attention in the Q-head (`dycon42/agent.py:231`, which does not depend on `exchange_claims`;
`docs/ABLATION_PLAN_LEARNING_LAYERS.md` §3.5). So noCons asks "is *exchanging* intentions worth anything", not "are
*teammate intentions* worth anything". Part 1.6 point 2 gives the likely reading: once the maps are merged and each
agent knows its teammates' positions, loads and skills, a learned predictor reaches most of what the exchange would
tell it.

**The candidates left**, and the arm that tests each one:

| Candidate | Arm | Status |
|---|---|---|
| the shared map (the information channel that noCons left on) | `tr_A_v42_noMap` (`v4.share_map: false`; config in the live tree only, user 2026-12-18) | training: seeds 1001 / 1003 / 1005 done, 1007 / 1009 / 1011 at 25.5-26.7 %, arm at 63.0 % of its steps at 15:03 JST; no S5 number yet (`chain_v42_noMap.log`). **Done at 18:59 JST:** 138.1, paired −12.6 (p = 0.077), Welch p = 0.033 (`ablations/v4.2/noMap/data/v42_noMap_paired.txt` (by rule; was `results_v42/v42_noMap_paired.txt`)) |
| the teammate predictions and "directives" | `noPred`; with noCons, a later `noCons_noPred` | done: −3.1, n.s. (Part 6.15) |
| the learned certainty in the fusion | `flatCert` | done: −2.6, n.s. |
| the teammates' intentions in the critic | `noCtxQ` | done: −8.2, n.s. |
| state-conditioned credit assignment | `vdn` | done: −29.0, p = 0.0003; essential, but shared with v4 |
| the learned memories | `noGRU`, `noMapMem`, `noMem` | done: −4.7, −6.2, −4.6, n.s. |
| the training signals of the claims | `job`, `pred`, `int` × {0, 0.2, 0.3} | done 2026-12-23: no weight beats 0.1 (Part 6.13) |
| the learned response Δ_self | v4.3; `noDelta` if v4.3 ≠ v4.2 | done: −11.1, p = 0.086, open |

**How `noMap` will be read** (Part 6.10). If it loses clearly while noCons lost nothing, the information that
matters travels in the map. If it also loses nothing, v4.2's agents at 0.1 L act mostly on what they see themselves
and on what they predict. The v4 analogue at test time (received maps not merged on a trained policy) cost only
−0.5 (`ablations/v4/_tables/data/robustness_S5.txt`, was `results_v4/robustness_S5.txt`, column `nomap`). A test-time
knockout shows how much a trained policy *uses* an input, not what the method would have learned without it, so the
two can differ.

**How `noMap` reads now (20:12 JST).** It lost (−12.6, lower on 5 of 6 seeds) while noCons lost nothing, so the
result points to the first branch above: the information that matters travels in the map. The two knockouts indeed
differ: −0.5 at test time on v4, −12.6 when v4.2 is trained without the map. Its paired sd (14.0) is just above the
range of the caution below, so a loss of this size on 6 seeds sits at the edge of detection (p = 0.077). The plan's
12-seed rule is written for losses of 5 to 9 points; a 12.6-point loss that misses p < 0.05 is, in this report's
reading, an equally good case for 12 seeds before a decision.

**A caution that applies to every arm here.** With 6 seeds and the paired sd seen so far (8.7 to 13.4), only
differences of about 9 to 14 points reach p < 0.05 (plan §1.1). v4.2's whole lead over v4 on 6 seeds (+7.5) is below
that line. An arm can therefore remove all of v4.2's gain and still read "NOT_WORSE". The plan's rule is the right
one: an arm that loses 5 to 9 points on most seeds is repeated on 12 seeds before any decision.

#### 7.3.2 Is agreement worth anything beyond prediction?

Across three generations, switching the agreement off has never cost a significant amount on all seeds:
- v4: averaging off, −4.1 (p = 0.45, 12 seeds);
- v4: replanning every 4 steps or only on events, −0.9 and −2.6 (n.s.);
- v4.2: claim exchange off, +1.9 (p = 0.698).
(Part 6.2, 6.10; Part 6.16 rank 7; rank 8 since the update of 20:12 JST.) The only significant consensus effects are small test-time knockouts on a
policy trained *with* consensus: no averaging −2.54 (paired p = 0.0026), no messages −6.15 (p = 0.0067), 5 seeds
(`results/2026-12-13_final_compare/data/FINDINGS.txt` items 11 and 16, was `r_evals/final_compare_20261213/FINDINGS.txt`).

**What is not known**, and why it matters for the project's claim:
- Whether a *fixed* agreement is as good as a learned one. v4.3 is a fixed rule: −11.1 against v4.2 (p = 0.086, 6 seeds), no
  answer yet (Part 6.15).
- Whether agreement helps under the conditions it was built for: joins and leaves, several invaders, a worse radio.
  None has been tested with a consensus ablation (Part 1.6, point 6).
- Whether it lowers conflicts on *targets*. Job conflicts and job switches (`M4_switch_rate`) are in every `episodes.csv`: the
  exchange lowers job conflicts (0.478 to 0.262 in v4.2), and the reward does not follow.

**The closest available comparison** is v4.3 against v4.2 noCons (152.6). Both have the same learned predictions;
one has a guaranteed agreement and the other has no exchange at all. They also differ in the `L_job` target, so this is an
indication only (Part 1.7). v4.5 against its own twin without exchange will be the one-variable test.

**Update 2026-12-27: agreement was reached, and it still did not pay.** v4.3 agrees almost never when messages are delayed
(Part 7.4, item 2), so the delay could have hidden the value of agreement. It does not. In the S5 episodes **without delay**:

| Run | Job-conflict rate | Reward | Paired difference to `noCons`, 95 % interval |
|---|---|---|---|
| `tr_A_v42_noCons` (no claim exchange) | 0.476 | 151.3 | |
| `tr_A_v42` | 0.128 | 148.6 | −2.7 [−14.7, 9.4] |
| `tr_A_v42_K5` (5 rounds) | 0.009 | 148.4 | −2.8 [−19.1, 13.4] |
| `tr_A_v43` (fixed rule) | 0.006 | 136.8 | −14.5 [−31.4, 2.5] |

- `K5` and v4.3 agree on more than 99 % of the comparisons and do not earn more than the arm without any exchange.
- v4 against its own `noCons` gives the same picture at every delay: +4.1, +4.5, +3.5 (12 seeds, p ≥ 0.38).
- **Limits.** The policies were trained on all delays mixed, and the intervals still allow a gain of about 9 to 13 points.
- **Reading.** On this task a better way of agreeing is unlikely to be enough. Two explanations remain, neither tested: the agents agree
  on jobs that ignore their own skills (Part 7.3.8), so an agreed plan is no better than each agent's own choice; and with 5 agents,
  6 resources that reappear at once and one invader, a conflict costs little.

Source: `scripts/oneoff/consensus_by_delay.py`, output in `ablations/v4.2/_tables/data/consensus_by_delay.txt` (328 / 337 / 335
episodes per seed with delay 0 / 1 / 2).

#### 7.3.3 Why does v4.2 share resource targets more than v4?

**The numbers.** Greedy replays, first 10 S5 scenarios, free (not carrying) agents. On a resource: v4 0.17 (per seed
0.14-0.21), v4.2 0.29 (0.26-0.35). Over all targets: v4 0.18, v4.2 0.32 [0.27-0.38]
(`ablations/v4.2/_tables/data/v42_homogeneity.txt`, was `results_v42/v42_homogeneity.txt`; the split by target kind in
`archive/v5/data/v5fl_plan_vs_behaviour_20261214/pairs_v42_jobs.log` and `pairs_v4.log`, was
`r_evals/v5fl_plan_vs_behaviour_20261214/`). The per-seed ranges do not overlap, but no test has been run (Part 5.8).
The job labels are as varied as v4's: same-job pairs 0.46 against 0.48, distinct jobs per step 2.33 against 2.29.

**Why it is a puzzle.** v4.2 uses v4's own decoding, in which agents with the same harvest colour are sent to
different resources by greedy matching (Part 4.4). The same decoder should give the same separation. It does not.

**Hypotheses, none checked:**
1. *One known resource, several harvesters* (Research log §23.4). If two agents both claim "harvest red" and only one
   red resource is on the map, the matching has nothing to separate them onto. v4.2 collects more than v4 (22.9
   against 21.7 on the same seeds), so its agents may hold harvest jobs more often, which makes this case more
   frequent.
2. *Different maps, same target.* The decoding runs on each agent's own map (Part 4.6: "the theorem covers the claim
   tables, not the maps"). Two agents that see different sets of resources can each be the "nearest" to the same
   one, and each decodes it as its own.
3. *Deliberate double-teaming.* Two agents heading to the same resource is a loss only if both arrive. If the second
   one turns away when the first picks up, the "collision" in the declared target costs nothing, and racing for a
   high-skill resource may even pay.

**What would separate them** (evaluation only, no training):
- For hypothesis 1: per step, count the agents holding each harvest colour and the known resources of that colour in
  each agent's map; report the share of same-target pairs that occur when harvesters outnumber known resources.
- For hypothesis 2: for each same-target pair, compare the two agents' map entries for that resource.
- For hypothesis 3: for each same-target pair, record whether both agents reach the resource, and the reward
  forgone (the second agent's distance travelled for nothing).
- Then a Welch test on the per-seed fractions, as for v5 (FINDINGS items 1 and 4).

**Why it matters.** Part 5.8 notes that target complementarity does not track reward in the current data: Mag1 has
the fewest shared resource targets (0.08), and v4.2 has the most among the explicit-job runs, yet both score above
v4. If hypothesis 3 holds, the gate measure used since 2026-12-12 (same-target pairs ≤ 0.25) is the wrong objective
for a reward-maximising team, and the homogeneity "problem" should be restated as "wasted travel".

#### 7.3.4 Homogeneous latent jobs (problem 3): kept open on purpose

**The decision.** The user keeps this problem open as evidence that an explicit job allocation is needed (Research
log §16.4). A learned assignment decoder was proposed and rejected as too close to UMBRA (same place).

**The evidence, and how it has changed.**
- v5 FL 0.62 and v5 EB 0.53 same-target pairs against v4's 0.18 (Welch on per-seed fractions, p < 0.0001;
  `results/2026-12-10_plan_homogeneity/data/homogeneity_summary.txt`, was
  `r_evals/plan_homogeneity_20261210/homogeneity_summary.txt`; FINDINGS items 1 and 4).
- v4.2 latent (claim consensus with latent jobs) failed its gate: 0.466 over 3 seeds against the 0.25 threshold
  (`archive/v5/data/gate_3seeds.txt`, was `results_v42/gate_3seeds.txt`).
- **The measure is biased** (2026-12-14, `archive/v5/data/v5fl_plan_vs_behaviour_20261214/README.md`, was
  `r_evals/v5fl_plan_vs_behaviour_20261214/README.md`). The latent decoders point an idle agent at **home**, the one
  entry that is always known, as a "no particular target" default. v5 FL free agents have home as their target in
  61 % of steps and reach it within 12 steps in only 5 % of those cases. Every pair of idle agents then counts as a
  collision. v4's default, the scout job, gives each scout a different ring point, so it never counts. On
  **resources only**: v4 0.17, v5 FL 0.15, Mag1 0.08, v4.2 latent 0.19 (same README).

**Reading.** On the targets that matter, the latent methods do not collide more than v4. What remains of problem 3
is a weaker claim: latent jobs leave many agents on the default (home pairs are 0.45 of FL's 0.63 and 0.26 of v4.2
latent's 0.47), so fewer agents get useful work. The README's own conclusion is that a fair gate would leave out
pairs whose shared target is home, or would measure the places actually reached. This is a **re-measurement, not a
redesign**, and it is compatible with the user's decision to keep the problem open. Whether to adopt the fair measure
for future gates is a user decision (§7.8).

#### 7.3.5 The gap to COPA

COPA's coach sees the whole state, so the gap is at least partly an information gap (Research log §10.5; Part
5.2, reading 1). On 12 seeds COPA is 164.9 ± 14.6 against v4.2's 144.6 ± 10.2 (−20.3, Welch p = 0.001)
(`results/2026-12-16_v42-seeds12/data/v42_12_compare_S5.txt`, section "All seeds, Welch vs +COPA_std", was
`results_v42/v42_12_compare_S5.txt`). The same file shows where it comes from. v4.2 **collects more** than COPA (22.1
against 19.9) and delivers more (20.1 against 17.9), but lets more invaders through (breaches 1.3 against 0.9).
Since a pick-up pays 10 × the agent's skill for that colour (Research log §2.4), COPA's remaining lead must come from
defence and from **which** resource each agent picks.

**Answered on 12 seeds (2026-12-27).** COPA minus v4.2 is +18.7 from pick-ups, −2.2 from deliveries and +3.8 from defence. Skill
per pick-up: COPA 0.645, `+AQMIX_memComm` 0.590, A-QMIX 0.563, v4 without averaging 0.525, v4 0.504, v4.2 0.497; chance is 0.497
and always taking the best colour 0.698. So the gap is mostly colour choice, and a part of it needs no coach: DyCon does not use
the robots' own skills (§7.3.8). At 0.2 L, COPA (3 seeds) is no longer ahead of v4.2: 146.4 against 154.9, Welch p = 0.329
(Part 5.4). That points at perception as the other part, with the caveat of §7.3.7, item 2.

#### 7.3.6 The number of rounds K, and when to run the consensus

- **v4.** Only K = 0 has been trained: 133.0 against 142.5 (−9.6, not significant; Research log §23.7 row 5). The
  timing question is answered: every 4 steps −0.9, on events only −2.6, both not significant, with about 4× fewer
  consensus messages for the 4-step schedule (Part 6.2).
- **v4.2.** `tr_A_v42_K5` (fuse, respond × 3, announce) is queued behind `noMap` (`ablations/v4.2/K5/data/chain_v42_K5.log`,
  was `results_v42/chain_v42_K5.log`, by rule). K ∈ {0, 1, 2} and the timing arms (`c4`, `cevent`) are not
  scheduled (Part 6.14). Update 20:12 JST: `noMap` is done and `K5` trains since 19:00 (same log, line 5). Update 2026-12-23: `K5` is done, −0.3 (p = 0.949).
- **v4.3.** K is not a free parameter there in the same sense. The theorem needs the component diameter D ≤ K, and
  with K = 3 only components of 5 or 6 agents in a chain can violate it (Part 4.6). A larger K would only cover rarer
  formations, so the K sweep matters more for v4.2 than for v4.3.

**Expected reading.** Given noCons, more rounds should not help v4.2's reward much. K5 is still useful: if K5 ≈ v4.2
≈ noCons, the number of rounds is irrelevant over the whole range from 0 to 5, and v4.2's message budget can be cut.
The rounds would then be justified only by the agreement guarantee (v4.3) or by conditions not yet tested (§7.3.2).

#### 7.3.7 Three unexplained observations

1. **The full view trains worse.** v4 with an unlimited view scored 116.9 ± 19.3 against 148.4 at 0.1 L (−31.4,
   p = 0.100, 3 seeds), and 0.5 L was not better than 0.1 L (`ablations/v4/_tables/data/obs_compare_S5.txt`, was
   `results_v4/obs_compare_S5.txt`). Part 6.5 gives a plausible, untested cause: the encoder's attention, the map
   and the jobs were built for a sparse local view, and with every entity visible the policy has more to learn to
   ignore in the same 7.5 M steps. A check would compare, at the full view, the encoder's attention entropy and the
   learning curves of the first 2 M steps against 0.1 L. Low priority, because the deployment target is a local view.
2. **COPA at 0.2 L is below its own 0.1 L seeds.** 146.4 ± 11.5 on seeds 1001 / 1005 / 1007, against 164.3, 186.7
   and 158.5 for the same seeds at 0.1 L (Part 5.4). Three seeds, no test. COPA's coach sees the whole state
   regardless of the agents' radius, so a larger local view should not hurt it. A first check is whether the
   radius changes anything else in COPA's configuration (its `launch.json` against `+COPA_std`'s).
3. **Mag1's batch gap.** The 6 later seeds of `+mag1A` scored 156.8 to 165.2; four of its 6 original seeds scored
   136.0 to 143.1 (`archive/mag/data/mag1_12_compare_S5.txt`; Part 5.11, caveat 3). No configuration or code
   difference between the batches is recorded. v4 and v4.2 show the opposite direction (their later seeds were
   weaker). Mag1 is archived, so this matters only as a warning: **a 12-seed result built from two launches should
   be checked batch by batch.** The same check applies to any future 12-seed run of v4.2 ablations.

#### 7.3.8 An agent's own skills never reach its own decision (added 2026-12-23)

**The problem.** A pick-up pays 10 × the agent's skill for that colour, so each agent should prefer the colours it is good at. In
v4.2, v4.3 and v4.4 the networks that choose an agent's own job and movement do not receive its own skills. They are only sent to
the teammates, whose predictions about the agent can use them.

**Cause.**
- The encoder gets zeros instead of the characteristics (`dycon42/agent.py:191`, `v4.c_in_encoder: false`,
  `dycon4/config/defaults.yaml:5`). This was decided for v4 on 2026-11-25: skills enter through the plan only.
- v4.2 replaced v4's plan scorer, the part that read the skills, by `pi_self`, which reads `[e, h, z]`
  (`dycon42/agent.py:217`). The response and the Q-head do not read them either. That step alone does not explain the problem: v4's
  scorer does read the skills, and v4 also chooses colours almost at random (0.504 on 12 seeds; 0.525 without averaging).

**Evidence.** S5, the 6 seeds 1001-1011, all kept. Skill per pick-up = (reward − deliveries − 4 × (caught − breaches)) /
(10 × pick-ups), from each run's `episodes.csv`. A random colour choice gives 0.497, always the own best colour 0.70.

| Rank | Run | Own skills are an input of its action | Skill per pick-up | Pick-ups per episode | Reward |
|---|---|---|---|---|---|
| 1 | `+COPA_std` | yes | 0.634 ± 0.028 | 19.3 | 158.0 |
| 2 | `tr_A_v4_noplanQ` | yes (`c_in_encoder: true`) | 0.600 ± 0.027 | 15.5 | 114.7 |
| 3 | `+AQMIX_memComm` | yes | 0.591 ± 0.020 | 16.8 | 124.0 |
| 4 | `tr_A_v4_auxQ` | yes (`c_in_encoder: true`) | 0.583 ± 0.030 | 16.5 | 117.4 |
| 5 | `+v4A_std` | only through the plan | 0.503 ± 0.004 | 21.7 | 143.2 |
| 6 | `tr_A_v43` | no | 0.498 ± 0.001 | 21.1 | 139.6 |
| 7 | `tr_A_v42` | no | 0.497 ± 0.002 | 22.9 | 150.7 |

This table is sorted by skill per pick-up, not by reward.

**What it says.**
- With the setting on, DyCon's own code chooses colours as well as A-QMIX (`noplanQ`, `auxQ`).
- Better colours go together with fewer pick-ups. v4.2 still earns more from pick-ups (about 114 points per episode) than memComm
  (99), because it makes more of them. The gain from a fix may therefore be small.
- `noplanQ` and `auxQ` are not a clean test: they also take the plan out of the acting Q-head.

**Decision (user, 2027-01-01).** v4.2 stays as it is. v4.5 gives every robot its own skills as an input and lets the robots share
learned values "robot × task", so that the plan can depend on who is good at what.

### 7.4 Open points of v4.3

**Update 2026-12-27:** v4.3 is trained (139.6, Part 6.15). The text below was written before the training.

v4.3 (Part 4.6; `dycon43/`) is implemented with 14 tests and has not been trained. The points below were found while
writing Part 4.6 and the plan. Each one should be decided **before** the chain trains v4.3 (chain arm 1), because a
change afterwards would mean retraining 6 seeds.

1. **A stale teammate claim can win round 0** (Part 4.6, "residual stale-claim case"). Round 0 still uses v4.2's
   `fuse_with` (`dycon43/agent.py:87`, `dycon42/agent.py:167-178`). It drops only the *same claimant's* older claim
   and otherwise ranks by p · γ^age. If an agent's held diagonal entry is a teammate's claim from the previous step
   (p = 0.99, now age 1, score 0.891), it beats the agent's fresh proposal with p = 0.85. This was checked by calling
   `fuse_with` on exactly these two candidates on CPU on 2026-12-18; no file holds the output, and no test covers it.
   - *Consequence.* The fresh proposal never enters the rounds. Agreement still holds (the theorem is not affected),
     but the team may agree on a step-old job. This is the reviewer's case of 2026-12-18 (the reason for freshness
     first, `dycon43/consensus.py:17-22`), reached through round 0 instead of the rounds.
   - *Fix, not applied:* use the freshness-first order in round 0 as well, at least on the agent's own column, and
     add a test like `test_relayed_old_own_claim_does_not_beat_the_fresh_proposal` (`dycon43/tests/test_v43.py:283`)
     for the round-0 path.
   - **Fixed 2026-12-18:** `V43Agent.fuse_with` (`dycon43/agent.py`) now applies the freshness-first order in round 0 too; test `test_round0_fresh_proposal_beats_held_stale_claim`.
   - *Why decide now.* Without the fix, v4.3 − v4.2 mixes a fourth change (a partly freshness-first fusion) into an
     arm that already changes three things (item 4).
2. **Delayed episodes reduce the rounds to almost nothing** (Part 4.6, a reading of the code, not measured). With a
   message delay d ≥ 1 every received claim is at least d steps old, so under freshness first it loses to any age-0
   claim the receiver already holds. After round 0 that covers the own column and every teammate column where a fresh
   prediction survived. The delay is drawn per episode from {0, 1, 2} (`dycon/env/scenario.py:267`), so about two
   episodes in three have d ≥ 1. In those episodes v4.3 runs close to noCons with predictions. This is not
   necessarily bad (noCons was not worse), but it means **v4.3's guarantee is active in about one episode in three**.
   *Measure:* evaluate the trained v4.3 separately on episodes with d = 0 and d ≥ 1, and log the share of columns
   whose winner changed during the rounds.
   - **Measured 2026-12-27** (`ablations/v4.3/_reference/data/v43_agreement_by_delay.txt`, script
     `scripts/oneoff/v43_agreement_by_delay.py`; 36 S5 episodes for each of the 6 seeds). Share of the steps in which two connected agents
     end with different claim tables: **9.1 % without delay** (0.2 % at almost no packet loss, 15 % at about 0.3), **99 % with a
     delay of 1 step and 98 % with 2**. The diameter condition fails in only 1 % of the steps. In training the share is 0.67, the share
     of delayed episodes. So the reading above holds: the guarantee works as proven, but only without delay.
3. **The theorem covers the claim tables, not the maps.** Each agent decodes the target of a job from its own map
   (`dycon43/agent.py:144`). Two agents that agree on every job can still go to different places, or (see §7.3.3,
   hypothesis 2) to the same place. An agreement on the decoded targets would need the maps to agree too. Nobody has
   checked whether v4's freshest-wins merge (`dycon4/tasks.py:178-182`, which also shifts a received entry by the
   message delay) can be written as a maximum under a total order, so that the same theorem would cover the maps,
   or whether that would change behaviour. Low priority until §7.3.3 is understood.
4. **v4.3 − v4.2 changes three things**: the response Δ_self is removed, the fusion key changes (freshness first, no
   route tie-break), and `L_job` acts on the round-0 proposal only (Part 1.7). The plan's `noDelta` arm (Δ ≡ 0, v4.2's
   order kept) separates the first from the other two. It is worth running only if v4.3 ≠ v4.2 (plan §7, item 1).
5. **The counters are not recorded when acting.** `cons_disagree` and `diam_gt_K` are computed only while the learner
   replays windows (`dycon43/agent.py:152`, `:163`), so the final evaluation on S5 gives no agreement rate. A small
   change to the evaluation would report them per test set. Without it, the claim "the guarantee held in x % of
   steps" can be made only from training replays, which are off-policy.

### 7.5 Open points of the environment and of the evaluation coverage

| Point | Status | Why it matters | What it would take |
|---|---|---|---|
| **Agents are penetrable** (user, 2026-12-12). The MPE contact is a soft penalty force (`core.py:140-141`, `:237-260`), so agents can overlap | open, not started | physical realism for the robot team; overlapping agents can share a resource cell or block nothing at home | an environment change, so every result so far would stop being comparable. It needs a flag (off by default) and retraining of the baselines that are compared with it. Plan mode first |
| **One invader slot in the map** (user, 2026-11-30): with several invaders the map tracks only the nearest seen one (`dycon4/tasks.py:77-84`) | postponed (user, 2026-12-07) | v4 / v4.2 / v4.3 cannot assign different interceptors to different invaders. Their multi-invader results are a lower bound (`dycon4/README.md`, Limitations) | k invader slots (ψ grows by 5 numbers per slot), intercept as a matched job like the harvest colours, training with several invaders (same README) |
| **Mode B with several invaders** refused (`dycon/env/dynamic_env.py:203-205`) | postponed (user, 2026-12-07) | no mode-B result on `S5_inv2` / `S5_inv3` | cone detection and tracking of the extra invaders in `dycon/env/sensing.py`, then tests |
| **Mode-B invader sightings are stale.** A sighting is stored at its reported position with its track age (`dycon4/tasks.py:136-141`) and dead-reckoned only from the next step (`:127-129`) | open (Research log §14.5) | in mode B the catch is limited by the 1-2 step sensing delay (Research log §9.3; Part 6.7) | advance a new invader sighting by its age with `advance_invader` (`dycon4/tasks.py:109`), as `merge` already does for message delays (`:181`). A one-line change, but it changes mode-B training, so it needs an arm |
| **Dynamic teams never evaluated.** No current model has been evaluated on D3to5, D5to3 or Dvar, and training never contains joins or leaves (`env.event_episode_prob: 0.0`; Part 3.6, 5.6) | open | joins and leaves are where an agreement on who does what should matter most (Part 1.6, point 6). v4 and v4.2 start a joiner's GRU state from zero (`dycon4/consensus.py:65-70`), a path that no evaluation has exercised | evaluation only: `final_eval` on the D-sets for `+v4A_std`, `+v42A`, and the baselines |
| **v4.2 and v4.3 are mode A only.** v4.3 refuses non-mode-A keys (`dycon43/agent.py:43-45`); v4.2 has no mode-B run (Research log §23.7 test 10) | open | the onboard cone is the deployment sensor | for v4.2, a `tr_Bego_v42` arm (test 10); for v4.3, mode-B support first |
| **Tunables never ablated**: α, ε_loc, τ_exp, γ_age, the scout radius, the seen-empty margin, λ_job and β in v4, λ_a / λ_m / λ_c in v4, β and r_reach in v4.2 (Part 2.12) | open, low priority | each was set by the brief or by assumption. Part 2.12 lists them as candidates | one arm each. Only γ_age and β are on the plan's list of further arms (plan §7, items 9 and 13) |

### 7.6 Closed, frozen and failed lines (for the record)

These are not open problems. They are listed so that the register is complete and nobody restarts a closed line by
accident.

| Line | Outcome | Why it stopped | Record |
|---|---|---|---|
| **v5** (task-agnostic jobs, EB and FL) | matched v4 (FL 140.2 on 12 seeds, +6.1, p = 0.33) but with homogeneous targets | archived; problem 3 kept open as evidence | Research log §16; Part 4.7; `archive/v5/` |
| **v4.2 latent** (claim consensus over latent jobs, ex "v6") | 132.9 on 3 seeds; gate failed (0.466 > 0.25) | killed by its gate after 3 seeds | Research log §23.2, §23.4; Part 6.12 |
| **Mag1** (MAGNET field over v5 EB claims) | 153.0 on 12 seeds, but +2.1 (p = 0.748) on the first 6; batch gap unexplained | archived | Research log §19, §22; Part 5.9, 5.11; `archive/mag/MAGNET_IMPLEMENTATION.md` |
| **Mag2** (reality-grounded learned field) | S5 15.2; the field collapses flat in the first 100k steps and agents stand still (action 0 in 99.9-100 % of steps) | **frozen** (user, 2026-12-15). Cause found: the short probes collapse with the field TD off (`nofield`: V_spread 0.001 and W 0.035 at 200k steps) and with the Q-loss detached from the field (`qdetach`: 0.0002 and 0.033). With the intent loss off (`noint`) they do not: V_spread 0.15, W 1.22, no-op share 0. So the intent loss causes the collapse. Superseded by Mag3 | `archive/mag/data/mag2_field_20261214/diag/README.md` and `timeline_{noint,nofield,qdetach}.jsonl` (was `r_evals/mag2_field_20261214/diag/`) |
| **Mag3** (field-only action, learned ingredients, no intent loss) | stage 1, 3 seeds: S5 77.6, field correlation with `reality.py` 0.40 | **stopped** by its bars (correlation ≥ 0.8 and S5 ≥ 134.1); stage 2 skipped. The field was about 20 reward units too low and was correct in shape only while an agent carried an item (weekly report) | `archive/mag/data/mag3_field_20261217/decision.json` (was `r_evals/mag3_field_20261217/decision.json`); `r_evals/campaign_20261217/week_2026-12-18.md` (no dry-run entry) |
| **Umbra1** (agree on prices, not on an assignment) | S5 23.5 ± 10.3 (6 seeds) | failed badly; aborted (user, 2026-12-15); code and results deleted (2026-12-16) | Research log §20; `docs/UMBRA_IMPLEMENTATION.md` §17; code in git history (commit `87f2a4b`) |
| **Learned assignment decoder** (Sinkhorn-like matching of agents to map entries) | proposed for problem 3 | rejected by the user as too close to UMBRA | Research log §16.4 |
| **p-value problem** ("Welch's t-test for real comparison") | resolved by the 12-seed protocol | all-seed Welch on 12 seeds is the main result | Research log §15 |
| **Strategy matrix for v4** (it assumed 3 latent roles) | done: the matrix, the page and the GIFs read v4's five job names | — | `dycon/strategy.py` (`job_names`), test `dycon4/tests/test_strategy_v4.py` |
| **Deployment memory** (GRU over long missions) | GRU reset every 73 / 37 steps: −4.0 / −5.3 (n.s., 6 seeds) | answered: periodic resets are a workable guard; the map carries most of the memory | Part 6.3; `ablations/v4/_tables/data/v4abl_compare_S5.txt` (was `results_v4/v4abl_compare_S5.txt`) |

**Lesson kept from the failed lines.** Each of Mag2, Mag3 and Umbra1 replaced v4's explicit, rule-based structure
(named jobs, map, fixed decoding) with a learned object that had to discover that structure from the team reward.
None reached v4. v4.2 latent and v5 kept the map but not the named jobs, and they lost complementarity. The
consistent reading (Part 6.16) is that the explicit job layer is the structural element that matters. Future work
should **remove** learned parts around it (v4.3, the chain), not replace it.

### 7.7 Next steps

The steps are ordered by their dependencies. Steps 7.7.1-7.7.3 are already scripted and need no new design. Steps
7.7.4-7.7.8 need a decision or a small change first.

#### 7.7.1 Finish campaign 2026-12-17 (done)

**Done 2026-12-23, 04:09 JST.** Results: Parts 6.10 and 6.13. The list below is the plan as it stood on 2026-12-18.

- **Order** (live `archive/scripts/chain_20261217.sh`): `noMap` (training) → `K5` → `job0`, `job2`, `job3`, `pred0`, `pred2`,
  `pred3`, `int0`, `int2`, `int3` → summary, commit and push.
  Update, 20:12 JST: `noMap` is done (18:59, Part 6.10, filled in); `K5` trains since 19:00 (9.4 % of its steps at
  20:12; `ablations/v4.2/K5/data/chain_v42_K5.log`, was `results_v42/chain_v42_K5.log`).
- **Expected end:** about Wed 23 Dec, early morning (weekly report `r_evals/campaign_20261217/week_2026-12-18.md`,
  no dry-run entry). Plan §6.2 estimates 2026-12-22 23:00 to 2026-12-23 18:30 JST from measured batch times. `K5` runs 5
  rounds per step and may be slower than the other arms (plan §6.2).
- **On arrival of each result:** the paired test against `tr_A_v42` is written by the chain
  (`v42_<arm>_paired.txt`). Part 6.10 (noMap, K5) and Part 6.13 (the coefficient arms) are filled in.
- **Reading the nine coefficient arms together.** Nine tests at once give about 0.45 false positives at p < 0.05 by
  chance (9 × 0.05). A Holm correction over the nine is the safe reading, and a single p just under 0.05 is a lead,
  not a result (plan §1.1).
- **What to watch:** `job0` and `int0` test whether v4.2's claims collapse without their training signal, as v4's plan
  did without one (`noplanQ`, plan entropy 0.007, Research log §17). Note that with `job0` the proposal is still
  trained by `L_int` (Part 6.13), so `job0` is not an "untrained proposal" arm.

#### 7.7.2 Merge, reorganise, test (done)

**Done 2026-12-23, 11:06 to 11:21 JST.** 735 moves and 464 approved deletions (`archive/MOVES.tsv`). Checked afterwards: all 76 run
tags resolve to their new folder; the 12-seed tables and the paired v4.2 vs v4 test come out identical from the new
layout, except the rows of the deleted Mag1 runs; 40 of 40 replayed episodes of a v4.2 policy are identical between the old and the
new code on the same device (CPU). The text below is the plan as it stood on 2026-12-18.

`archive/scripts/after_campaign_20261217.sh` does this unattended. It waits for the campaign's done marker and its
commit and push, merges `reorg-v43` into `results-v4`, applies the results reorganisation, runs the unit tests (CPU,
in the container) and starts the ablation chain. Any failure stops it **before** any training (`:2-16`).

Two preconditions were **not met** when this part was written (checked 2026-12-18, about 15:10 JST):
1. The script refuses to start while the live `archive/scripts/host_commit_20261217.sh` differs from this branch's copy
   (`after_campaign_20261217.sh:56-58`). The two files differ at line 27, the push command: the branch uses a
   deploy-key push, the live copy a plain `git push origin HEAD` (`cmp` / `diff` of the two files). The script's own
   comment says the live push line must be patched in place first (`:6-7`). The live `host_commit_20261217.sh` is
   running (process started 2026-12-16 22:43) and still waits in its loop on line 11 for the done marker. How the
   edit is made matters, because bash reads a running script from its open file as it goes:
   - a tool that writes a new file (for example `sed -i`) leaves the running process reading the old one, so the
     `cmp` check would pass while the old push line runs;
   - a write into the same file that keeps lines 1-11 unchanged is read when bash reaches the block.

   In both cases the old line fails over to hourly retries, and a push made by hand is detected (lines 26-30).
2. The merge refuses a branch with uncommitted changes (`:70-71`). `reorg-v43` has many uncommitted changes
   (`git status --short` lists 207 entries in this worktree), including this report. **Commit `reorg-v43` before the
   campaign ends** (a user step; agents of this task do not commit).

Two more checks before the merge:
- Files changed in both trees should merge cleanly. Plan §5.1 found the `noMap` tag clash, which is fixed (this
  branch's arm is now `noMapMem`). `dycon42/tests/test_v42_arms.py` is changed in both: this branch edits the import
  on line 23, the live tree adds a `noMap` test at lines 111-119. These are different hunks, so a text merge should
  succeed (not tried). The live tree's untracked `dycon42/config/v42_noMap.yaml` has no counterpart on this branch,
  so it does not conflict.
- `reorganize_20261217.py --apply` refuses while a training lock is held or a training process is alive
  (`reorganize_20261217.py:22`; the dry run's header shows this refusal). Plan §5.2 describes how a duplicate chain could
  make the done marker appear while an arm still trains. The duplicate was stopped on 2026-12-18 at 09:59:45 JST
  (`ablations/v4.2/_tables/data/chain_20261217.log`, was `results_v42/chain_20261217.log`).

After the reorganisation, `archive/MOVES.tsv` exists and the old paths of the Research log can be resolved with it
(see "How to read this report").

#### 7.7.3 The ablation chain on v4.2's learned layers (done)

**Finished 2026-12-27, 15:48 JST, 10 arms, no failure.** Results: Part 6.15. The text below is the plan as it stood before.

**Started 2026-12-23, 11:21 JST, with 10 arms:** the user added DyCon v4.4 (`rule` and `learned`, Part 4.10) right after v4.3; the
seven v4.2 arms follow. Expected end about 2026-12-27 to 28.

`scripts/chain_ablations_20261217.sh`: 8 arms, 6 seeds each (1001-1011), 3 in parallel, mode A at 0.1 L, S5
`best_val`, paired against `tr_A_v42` on the same seeds. The full design is `docs/ABLATION_PLAN_LEARNING_LAYERS.md`;
Part 6.15 summarises it. Estimated 83.5 to 95.4 h, ending about 2026-12-26 10:30 to 2026-12-27 18:00 JST if it
starts on time (plan §6.4; an estimate from measured arm times, not a measurement).

| Order | Arm | Question | What each outcome means |
|---|---|---|---|
| 1 | v4.3 (`tr_A_v43`) | is a learned response needed? | ≈ v4.2: the rule with a proof replaces it at no cost. < v4.2: the response does something a rule does not. > v4.2: the response or the old fusion did harm (Part 1.7) |
| 2 | `noGRU` | do the map and the claim table replace the learned memory? | a loss near v4's `gru5` (−25.0): the GRU carries what they do not. Under ~9: not detectable at n = 6 |
| 3 | `noMapMem` | does v4.2 need the rule-based memory? | a loss is expected (fewer harvest jobs become available); v4's `mapS` −17.7 (n.s.) |
| 4 | `noMem` | a memoryless v4.2 "like standard COPA" (user) | if the loss is much smaller than the sum of 2 and 3, the two memories back each other up |
| 5 | `noPred` | do the predictions and directives help or inject wrong claims? | with noCons it bounds the value of all teammate-intention information |
| 6 | `flatCert` | does the max fusion use real information in the learned certainty? | also decides whether v4.3 should keep p in its key |
| 7 | `noCtxQ` | does the value need the teammates' intentions? | v4's analogue (no plan in Q) cost 25-29 points, but there it also removed the plan's only training signal |
| 8 | `vdn` | does the gain need state-conditioned credit assignment? | no v4 evidence |

**Two additions recommended before the chain starts** (both small, both from plan §4 and §7.4 here):
- **Agreement-side measures for every arm.** Run `dycon42.homogeneity` (same-target pairs, `dycon42/homogeneity.py`) on
  the `best_val` checkpoints of `noPred`, `flatCert`, `noCtxQ` and v4.3, and record `cons_disagree` in the v4.3
  evaluation (§7.4, item 5). Several arms are expected to change *how the work is divided* without a reward change
  that 6 seeds can show.
- **A rule for the follow-up.** Any arm that loses 5-9 points on most seeds gets 6 more seeds (to 12) before a
  conclusion (plan §1.1).

#### 7.7.4 v4.3: before and after training

Before the chain trains v4.3 (decision points; see §7.4 for the reasons):
1. Decide whether to apply freshness first in round 0 (§7.4, item 1). If yes: the change, a test for the round-0
   path, and a rerun of `dycon43/tests/test_v43.py` in the container. **Done 2026-12-18** (it follows the user's freshness-first decision).
2. Decide whether to add per-episode-delay logging, so the d = 0 and d ≥ 1 episodes can be told apart in the
   evaluation (§7.4, item 2).

After v4.3 is trained:
3. Read it against both v4.2 (150.7) and v4.2 noCons (152.6), on the same 6 seeds (Part 1.7).
4. If v4.3 ≠ v4.2: run `noDelta` to separate the response from the fusion key (plan §7, item 1).
5. If v4.3 ≈ v4.2 ≈ noCons: the agreement layer adds no reward at this setting. The remaining case for v4.3 is then
   the guarantee itself (auditability, Part 1.6 point 4) and the untested conditions (dynamic teams, several
   invaders). Test those before adopting v4.3 as the main version.

#### 7.7.5 Evaluation-only work (no training; can run whenever the GPU is free of training)

These need only the existing checkpoints and can fill idle GPU time between arms. They answer several open rows of
the register at low cost.

| Item | Checkpoints | Answers | Research log §23.7 test |
|---|---|---|---|
| Robustness: packet loss 0.3 / 0.6 / 0.9, no averaging, no map, K = 0 | `tr_A_v42` (6 seeds); later v4.3 | how much a trained v4.2 relies on the radio, comparable with v4 (Part 6.9, T6.9b) | 11 |
| Knockouts: claims uniform, ctx zeroed, no fusion | `tr_A_v42` | what the trained policy actually uses (plan §7, item 12) | 12 |
| Generalisation sets S3, S4, S5_inv2, S5_inv3 and the dynamic sets D3to5, D5to3, Dvar | `+v42A`, `+v4A_std`, baselines | the dynamic-team gap (§7.5) and the v4.2 rows still missing | 13 |
| Same-radius baselines at 0.2 L in one table with v4.2 | `tr_COPA_obs02`, `tr_AQMIX_obs02`, `tr_A_v42_obs02` | test 14 (the runs exist; Part 5.4 already ranks them on trimmed seeds) | 14 |
| Resource-target diagnosis (three hypotheses) | `tr_A_v42`, `+v4A_std` | §7.3.3 | 15 |
| Skill per pick-up and the reward decomposition of Research log §10.5 | `+v42A`, `+v4A_std`, `+COPA_std` | how much of the COPA gap is colour choice and how much defence (§7.3.5) | — |
| Fair homogeneity measure (resource pairs, or places reached) for every run | all runs with a homogeneity table | §7.3.4 | — |

#### 7.7.6 v4 ablations not yet repeated on v4.2 (not scheduled)

From Research log §23.7 and Part 6.14, after the chain:

| Test | v4 result | Value for v4.2 |
|---|---|---|
| 3. Radius 0.5 L / unlimited | −4.2 / −31.4 (n.s., 3 seeds) | low: the trend is already clear for v4, and v4.2 equals v4 at 0.2 L |
| 5. K ∈ {0, 1, 2} | K = 0 −9.6 (n.s.) | medium: decide after K5 (§7.3.6) |
| 6. Consensus timing (`c4`, `cevent`) | −0.9 / −2.6 (n.s.) | low, given noCons |
| 7. Memory windows (`gru5`, `mapS`, `gru73`, `gru37`) | `gru5` −25.0 (p = 0.008) | replaced by the chain's full removals (`noGRU`, `noMapMem`, `noMem`); the deployment resets only if `noGRU` loses |
| 8. Frozen schedules | −19.5 (n.s.) | low: the decision for v4 was "keep unfrozen" |
| 10. Mode B (ego sensor) and the sensor sweep | mode B −17.1 (p = 0.002); range helps (+20.6 at 2 m) | **high for deployment**: the onboard cone is the real sensor. Start with `tr_Bego_v42` at the standard cone, then 120° × 2 m |

#### 7.7.7 Further arms, after the chain (plan §7)

Each one waits for a result that decides whether it is needed:
- `noDelta` (only if v4.3 ≠ v4.2);
- `noCons_noPred` (after `noPred`; does any teammate-intention information matter?);
- `noCtx` and `ctxMean` (only if `noCtxQ` shows that ctx matters);
- `piSelfFrozen` (= `job0` + `int0`) and `piSelfRule` (after the coefficient arms);
- `noAux` and `auxNoGrad` (after the nine λ arms);
- `iql` (after `vdn`);
- `beta` and `gamma_age` sweeps;
- `encFrozen` / `encNoMHA`. These would move every method at once, so they do not answer a DyCon question
  (plan §3.1).

Not on the plan's list, but open in this register: **longer training** for v4.2 (its best checkpoints come at 7.0-7.5 M
of 7.5 M, Research log §23.6). A 10 M-step arm on the 6 reference seeds would say whether the budget is binding. The
baselines would then need the same budget for a fair comparison, which makes it expensive. Run it only if the chain
leaves v4.2 (or v4.3) as the main version.

#### 7.7.8 Reviews

Three reviews belong on the path. None is scripted.

1. **Code review of v4.3 before it trains.** The reviewer of 2026-12-18 found the relayed-old-claim case, which
   changed the fusion order (`dycon43/CHANGELOG.md`). Writing Part 4.6 found a second instance of the same problem
   in round 0 (§7.4, item 1). Both were found by reading the code against the theorem's assumptions. A second look
   at the round-0 path, at the delay handling (`dycon43/agent.py:112`) and at the counters should come before 6 seeds
   are spent on it.
2. **Review of the merge** (`reorg-v43` into `results-v4`). This branch moves code (v5 into `archive/v5/`, Mag
   documents into `archive/mag/`), renames an arm (`noMapMem`), changes `dycon42/config/defaults.yaml` and adds
   `dycon43/`. Run the full unit test suite of every package after the merge (step 4 of `after_campaign`, `:12`),
   plus a dry run of the chain. Check that `dycon.paths.find_run("tr_A_v42")` resolves to
   `ablations/v4.2/_reference/data/tr_A_v42` after the reorganisation, because the chain depends on it (plan §4).
3. **Review of this report against the Research log.** The user's rule is that no sentence is deleted. Check it
   mechanically: every line of the previous `docs/TECHNICAL_REPORT.md` must appear unchanged in Appendix A. Then check
   the numbers in Parts 1-7 against their cited files. Paths should be checked after the reorganisation, when the new
   paths exist. Facts that could not be verified while writing are listed with each part; for this part, see the
   end of §7.8.
   The mechanical half of this check is `scripts/oneoff/check_report_coverage.py`: it compares every non-empty
   line of the previous report (its git `HEAD` version, last changed in commit `2e96f00` on 2026-12-16; headings
   compared without their leading `#`) with this report, prints any line that is missing and exits 1 if one is.
   It passed when the parts were assembled on 2026-12-18; run it again after any edit of Appendix A.

### 7.8 Decisions that need the user

| # | Decision | Options | Recommendation and reason |
|---|---|---|---|
| 1 | **(done)** Patch the push line of the running `host_commit_20261217.sh` in the live tree (§7.7.2) | patch in place / let it push with the old line and update `after_campaign`'s check / push by hand | whichever the user prefers. `after_campaign` will not start until the two files match |
| 2 | **(done)** Commit `reorg-v43` before the campaign ends (§7.7.2) | — | required by `after_campaign` step 2 |
| 3 | Freshness first in round 0 of v4.3 (§7.4, item 1) | fix before training / train as is and fix later | fix before. Otherwise v4.3 − v4.2 mixes in a fourth change, and the agreed job can be a step old. **Fixed before training (2026-12-18).** |
| 4 | Agreement-side measures in the chain's evaluation (§7.7.3) | add / skip | add. They cost evaluation time only and are the measures in which a consensus effect could still show |
| 5 | Fair homogeneity measure for future gates (§7.3.4) | keep the gate as is / count resource pairs only / measure places reached | resource pairs, reported next to the old measure, so problem 3 stays open as decided but is measured fairly |
| 6 | Mode B for v4.2 (§7.7.6, test 10) | schedule after the chain / later | after the chain: it is the deployment sensor, and no v4.2 result exists there |
| 7 | Non-penetrable agents (§7.5) | flag in the environment + baseline retraining / postpone | postpone until the v4.2 / v4.3 decision is made. Every comparison would have to be retrained |

**Facts in this part that could not be verified from a file:**
- The round-0 stale-claim case (§7.4, item 1) rests on a CPU check run for Part 4.6 whose output is not stored.
- The delayed-episode consequence (§7.4, item 2) is a reading of the code, not a measurement.
- That `dycon42/tests/test_v42_arms.py` merges without conflict is inferred from the two diffs, not tried.
- The ETAs (campaign end, chain end) are estimates from earlier arm times (plan §6), not measurements.

---

## Appendix A. Research log (the report up to 2026-12-17, kept word for word)

This appendix is the previous `docs/TECHNICAL_REPORT.md` as committed in git (`HEAD`, last changed in commit
`2e96f00` on 2026-12-16), word for word. The only change is that every heading outside a code fence is demoted by
one level (`#` becomes `##`, `##` becomes `###`, ...), so that the log sits below this appendix's heading; its own
title therefore appears as a level-2 heading. Its section numbers (§0-§23) and its own "Appendix A. Default
hyperparameters" and "Appendix B. File map" are cited elsewhere as "Research log §N" and "Research log, Appendix
A/B". Its paths are the old ones (`results_v4/`, `results_v42/`, `r_evals/`, ...); the preface explains how to find
where they went. `scripts/oneoff/check_report_coverage.py` checks that the text between the two markers below is
exactly the old report with demoted headings, and that every line of the old report is still in this file.

One later edit is deliberately not applied here: on 2026-12-18 the working copy of the old report had its §19 line
"**Design:** `docs/MAGNET_IMPLEMENTATION.md`." changed to point to `archive/mag/MAGNET_IMPLEMENTATION.md`, because
the MAGNET design record moved there on that day. The log keeps the committed wording; the new place is given in
Part 4.8 and Appendix B.3.7.

**Note on §23.7 (2026-12-23).** The campaign table there marks λ_int = 0 and 0.3 as WORSE and calls them "significantly worse".
Those are uncorrected p-values. 13 arms were tested against the same reference; after a Holm correction none is significant
(`int0` 0.44, `int3` 0.58, `noMap` 0.85). The current reading is in Part 6.13.

<!-- research-log:begin (verbatim; headings demoted by one level) -->

## DyCon vs COPA vs A-QMIX: technical report

*State of the project on 2026-11-24; sections 15–23 updated up to 2026-12-15. Every formula is taken from the code (file and function given). Every number
is recomputed from `results/` at the time of writing. Paths are relative to `src/marl-copa/`.*

---

### 0. Summary

> **Update 2026-12-15: DyCon v4.2 is the best DyCon version on the same seeds (§23).** It keeps v4's jobs and map, and replaces the averaged
> plan with per-agent claims fused by maximum certainty (3 rounds), with the teammates' intentions in the critic.
> - S5, 6 seeds: 150.7 ± 6.0, defence 80.4 %, against v4 143.2 on the same seeds (+7.5, paired p = 0.23) and 134.1 on
>   v4's 12 seeds (p = 0.004).
> - At radius 0.2 L (6 seeds): 155.8 against v4's 155.3 on the same seeds (paired p = 0.85): equal.
> - **12 seeds (2026-12-16):** 144.6 ± 10.2 against v4's 134.1 on the same 12 seeds (paired +10.6, p = 0.023); trimmed
>   (2 of 12 removed) 147.9 against 138.3 (Welch p = 0.049). v4.2 does not beat COPA (169.4).
> - The v4 ablations repeated on v4.2 (consensus and coefficient arms) and Magnet3 run in the 2026-12-17 campaign (§23.7).
> - The tables below are the original 3-seed state of 2026-11-24.

**Task.** A team of 3–5 robots (up to 6 in the dynamic sets) shares a 6.5 m × 6.5 m arena. They collect coloured
resources, carry them home, and intercept an invader that walks towards home. Each robot has its own skill per
colour and its own speed. The team reward is COPA's, unchanged (§2).

**Methods compared.** All of them are trained centrally (CTDE) with the same monotonic A-QMIX mixer, which
sees the global state during training only.

| Method | What an agent knows when it acts | Communication |
|---|---|---|
| **A-QMIX** | its own local view (radius 0.65 m) | none |
| **A-QMIX-full** | the whole map (every entity) | none (full observability is an oracle) |
| **COPA** | its own local view + a strategy vector from an **omniscient coach** every 4 steps | coach → agents downlink |
| **DyCon** (this work) | its own local view + what its neighbours tell it: K = 3 rounds of **decentralised consensus** on an agent × role plan, plus an 8-number observation summary ψ | agent ↔ agent radio, radius 2.6 m, lossy, delayed |

**Headline results (test set S5: 5 agents, unseen characteristics, 1000 stored episodes, mean ± std over 3 seeds, mode A).**

| Method | Reward | Defence success | Resources | Comm. bytes / step |
|---|---|---|---|---|
| COPA | **168.2 ± 16.9** | 0.88 | 19.9 | 658 (downlink) |
| A-QMIX-full | 154.4 ± 18.0 | 0.75 | 19.7 | 0 |
| DyCon, new training | 126.9 ± 4.3 | 0.70 | 18.1 | 1638 |
| DyCon, old training + invader in ψ | 120.0 ± 10.7 | 0.70 | 15.9 | 1887 |
| DyCon, old training | 117.7 ± 5.3 | 0.66 | 16.9 | 1646 |
| A-QMIX | 115.4 ± 15.2 | 0.66 | 16.3 | 0 |

**Main findings.**
1. **DyCon is above A-QMIX but not yet significantly.** The new training is +11.4 reward (+10 %) above A-QMIX,
   but with 3 seeds and A-QMIX's large seed spread this is not significant (Welch p = 0.32). The old training is
   level with A-QMIX (+2.3, p = 0.83).
2. **In the new training the role consensus is idle.** In every seed and in both modes the plan rows stay
   uniform for the whole run: the role entropy stays at ln 3 ≈ 1.10, so every agent's role input is
   z_i ≈ (⅓, ⅓, ⅓) and carries no information. In the old training the plans do sharpen (entropy 0.07), but the
   roles are not spread across the team, and that training is no better than A-QMIX. So **the gain of the new
   training cannot come from role agreement**. The candidates are the ψ read in the Q-head, the coherence reset,
   and the plan losses' side effects (§10.4).
3. **The gap to COPA / A-QMIX-full is an information gap.** The global methods pick resources that match the
   agent's skill (mean skill per pick-up 0.63–0.65 against 0.55–0.56) and almost never let an unseen invader
   through (0.0–0.17 unseen breaches per episode against 0.70–0.88). Neither is what the current consensus
   shares (§10.5).
4. **DyCon is much more stable across seeds.** Its seed std is 4–5 reward points against 15–18 for every
   baseline. The exception is old + invader-in-ψ, where one seed out of three (1003) learned a distinct
   defending strategy (§12.3).
5. **Mode B (onboard cone + global frame) is flat at about 121–124 for every DyCon variant.** Invaders are
   almost always seen there, but are caught only about half the time: the 1–2 step perception delay is the
   bottleneck, not the knowledge (§9.3).

**Open leads (§14):** more seeds; frozen schedules (ε and T_r end at 5M); a larger observation area; and,
added by this report, two ablations that isolate the consensus itself (`--K 0`, and the new training without
plan losses or without the ψ read).

---

### 1. Notation

| Symbol | Meaning | Value |
|---|---|---|
| $N$ | agent slots in the world | 6 |
| $n_t$ | active agents at step $t$ | 3–5 training, 5 in S5 |
| $\mathcal{A}$ | actions: no-op, −x, +x, −y, +y | $\lvert\mathcal A\rvert = 5$ |
| $m$ | latent roles (meant as collect / defend / deliver) | 3 |
| $K$ | consensus rounds per step | 3 |
| $H$ | hidden size (encoder, GRU, MLPs) | 128 |
| $d_c$ | characteristics $c_i = [c_{i,r}, c_{i,g}, c_{i,b}, v_i]$ | 4 |
| $d_\psi$ | size of the observation summary ψ | 8 (+4 with `--invader-psi`) |
| $\rho_o$ | observation radius (mode A) | 0.1 L = 0.2 sim = 0.65 m |
| $r_c$ | communication radius | 0.4 L = 0.8 sim = 2.6 m |
| $T_r$ | role temperature | 1.0 → 0.3 |
| $\alpha,\ \varepsilon,\ \varepsilon_{loc}$ | consensus memory, step size, local weight | 0.7, 0.5, 0.5 |
| $\tau_{exp}$ | row expiry (steps without news) | 3 |
| $\gamma$ | discount | 0.99 |
| $M_i$, $M^{\ast}$ | local visibility mask of agent $i$; global "exists" mask | – |

Distances are in simulator units (sim): the arena is $[-1, 1]^2$, so $L = 2$ sim = 6.5 m and 1 sim = 3.25 m.

---

### 2. Environment

Code: `copa/environment/mpe84.py` (COPA's scenario, unmodified), wrapped by `dycon/env/dynamic_env.py`
(team changes, event log), `dycon/env/scenario.py` (episode sampling) and `dycon/comm.py` (radio).

#### 2.1 Entities

| Entity | Count | Size (radius, sim) | Behaviour |
|---|---|---|---|
| agent | 6 slots, $n_t$ active | 0.04 | moves with the 5 discrete actions |
| home | 1, at the origin | 0.08 | fixed |
| resource | 6 = 2 red, 2 green, 2 blue | 0.05 | respawns at once after a pick-up, uniformly in the ring $0.4 \le \lVert p\rVert < 0.95$, at least 0.1 from the other resources |
| invader | 1 | 0.03 | spawns at $\mathrm{clip}(1.42(\cos\theta, \sin\theta), \pm 0.99)$, $\theta \sim U[0, 2\pi)$, so at a radius between 0.99 and 1.40; walks **0.05 sim per step straight to home**; after it is caught or breaches, respawns after $U\{1..10\}$ steps |

An invader that nobody stops reaches home in $(r_0 - 0.12)/0.05 \approx 17$–26 steps, so an episode of 145
steps sees about 5–7 invaders. A collision ("touch") is $\lVert p_a - p_b\rVert \le s_a + s_b + 0.01$.

#### 2.2 Dynamics (`copa/multiagent-particle-envs/multiagent/core.py`)

Action $a \in \{0, \dots, 4\}$ gives a unit direction $u_a \in \{0, -e_x, +e_x, -e_y, +e_y\}$. With the agent's
speed characteristic $v_i$, mass 1, $\Delta t = 0.1$ and damping 0.25:

$$
\mathbf v \leftarrow 0.75\,\mathbf v + 5 v_i\, u_a\, \Delta t,\qquad
\mathbf v \leftarrow \mathbf v \cdot \min\!\Big(1, \frac{v_i}{\lVert \mathbf v\rVert}\Big),\qquad
\mathbf p \leftarrow \mathbf p + \mathbf v\, \Delta t .
$$

So $v_i$ sets both the acceleration ($5 v_i$) and the top speed ($v_i$ sim/s).

#### 2.3 Characteristics (`dycon/env/scenario.py: sample_chars`)

| | Skills $c_{i,r}, c_{i,g}, c_{i,b}$ | Speed $v_i$ |
|---|---|---|
| Training and Val | each from $\{0.1, 0.5, 0.9\}$ | from $\{0.3, 0.5, 0.7\}$ |
| Test sets (S3, S4, S5, D…) | each $\sim U[0.1, 0.9]$ | $\sim U[0.2, 0.8]$ |

The test characteristics are never seen in training: S5 measures generalisation to new robots.

#### 2.4 Reward (`mpe84.Scenario.reward`, unmodified)

Per agent $i$ and step, evaluated in agent order. The **first matching branch returns**:

1. **Breach.** If the invader is alive and touches home: $r^i \mathrel{-}= 4$, the invader dies. Only the first
   agent evaluated in that step is charged, so a breach costs the team exactly −4.
2. **Catch.** If the invader is alive and touches agent $i$: $r^i = +4$, the invader dies.
3. **Pick-up.** If agent $i$ holds nothing and touches a resource of colour $k$: $r^i = 10\, c_{i,k}$, and it
   now holds $k$.
4. **Delivery.** If agent $i$ holds a resource and touches home: $r^i = +1$.

$$
r_t = \sum_{i=1}^{N} r_t^i, \qquad \text{M1 (episode reward)} = \sum_{t=0}^{144} r_t .
$$

**Consequences.**
- **Pick-ups dominate.** One pick-up is worth 1–9 points, on average about 5.5 for DyCon. In S5 about 80 % of
  the return is pick-ups (§10.5).
- **Choosing the colour matters.** Picking the colour of one's best skill instead of a random one is worth up to
  $10\,(\max_k c_{i,k} - \bar c_i)$ per pick-up, about +2 on average with test skills.
- **A defence is a swing of 8.** A catch (+4) instead of a breach (−4).
- **Deliveries are cheap (+1).** But an agent must deliver before it can pick up again, so they gate the
  pick-up rate.

#### 2.5 Episodes and team composition

| | Team | Events (join / leave) | Characteristics |
|---|---|---|---|
| Training (user choice) | fixed per episode, $n \sim U\{3,4,5\}$ | none | train |
| Val = `val35` (checkpoint choice) | fixed, 3–5 | none | train |
| S3 / S4 / S5 | fixed 3 / 4 / 5 | none | test |
| D3→5 / D5→3 | starts 3 / 5 | joins / leaves every $\nu \sim U\{8..12\}$ steps | test |
| Dvar | starts 4, kept in 2–6 | mixed 50/50 | test |

- Every episode lasts **145 steps**.
- Agents start evenly spaced on a circle of radius 0.12 around home.
- A joiner gets the least recently freed slot and a uniform position in $[-0.95, 0.95]^2$. A leaver is chosen
  uniformly at random and drops what it holds.
- All test sets are generated once, stored with SHA-256 hashes (`dycon/scenarios/`), and shared by every method.

#### 2.6 Radio channel (`dycon/comm.py`), DyCon only

- **Graph:** $G_t[i,l] = 1 \iff i \ne l$, both active and $\lVert p_i - p_l\rVert \le r_c = 0.8$ sim (2.6 m).
- **Loss:** per episode $p \sim U(0, 0.3)$. Every directed message (receiver, sender, round) is dropped
  independently with probability $p$:
  $\mathrm{link}^{(k)}_t[i,l] = G_t[i,l]\cdot \mathbb 1[u^{(k)}_{il} \ge p]$.
- **Delay:** per episode $d \in \{0, 1, 2\}$ steps. Every message of the episode arrives $d$ steps late. The
  range is checked when the message is received.
- **Test averages (S5):** $\bar p = 0.149$, $\bar d = 1.01$.

The baselines do not use the radio. COPA's coach broadcasts with no loss and no range limit: it is omniscient
by design.

---

### 3. Observations

#### 3.1 Raw arrays (`dycon/env/dynamic_env.py: observe`)

| Key | Shape | Content | Who may use it |
|---|---|---|---|
| `o` | $[N, 14]$ | per agent: velocity (2), **absolute position** (2), held colour one-hot (4: none, r, g, b), last touched one-hot (6) | agents, through their mask (mode A) |
| `e` | $[8, 7]$ | per landmark (home, 6 resources, invader): position (2) + type one-hot (5) | agents, through their mask (mode A) |
| `c` | $[N, 4]$ | characteristics $[c_r, c_g, c_b, v]$ | own row always; other rows through the mask |
| `m` = $M_i$ | $[N, N+8]$ | local visibility | the agent (mode A) |
| `ms` = $M^{\ast}$ | $[N, N+8]$ | "exists / alive" mask | **mixer, coach and A-QMIX-full only** |
| `links`, `delay` | $[K, N, N]$, scalar | which messages arrive | DyCon (it is the radio's output, not knowledge) |
| `ob_self`, `ob_tok`, `ob_mask` | | mode-B sensor output | the agent (mode B) |

#### 3.2 Mode A: visibility disc (`mpe84.fill_observability_mask`)

$$
M_i[j] = \mathbb 1\big[\text{$i$, $j$ alive}\ \wedge\ \lVert p_i - p_j\rVert \le \rho_o\big]\ \ (\text{agents}),\qquad
M_i[k] = \mathbb 1\big[\text{$k$ alive}\ \wedge\ \lVert p_i - p_k\rVert \le \rho_o + s_k\big]\ \ (\text{landmarks}),
$$

with $\rho_o = 0.2$ sim (0.65 m). The frame is **global** (absolute coordinates). An invader moving at 0.05/step
enters a standing agent's disc (radius 0.23 for it) only about 4–5 steps before reaching that agent.

#### 3.3 Mode B: onboard cone (`dycon/env/sensing.py`, DyCon only)

- **Cone:** aperture $\varphi = 120°$, length $R = \sqrt{2A/\varphi}$ with $A = \pi(0.1L)^2 = 1.327\ \text{m}^2$
  (the same area as mode A's disc), so $R = 1.126$ m = 0.346 sim. No occlusion.
- **Heading:** $\theta_i$ = direction of the velocity, held while the speed is ≤ 0.05 sim/s.
- **Detection:** entity $j$ is detectable iff $\lVert p_j - p_i\rVert \le R + s_j$ and
  $\lvert \text{bearing}\rvert \le \varphi/2$. It is then detected with probability $p_d \sim U(0.7, 1)$ (per
  episode), with position noise $\mathcal N(0, \sigma^2 I)$, $\sigma \sim U(0, 0.05L)$ (per episode), and
  delivered $d_p \in \{1, 2\}$ steps late.
- **Tracks:** a detection stays as a track with a growing age for up to 5 steps after the last detection.
  Its position is frozen.
- **Token (10 numbers):** $[\,\text{position}\ (2);\ \text{type over \{agent, home, r, g, b, invader\}}\ (6);\ q\ (1);\ \text{age}\ (1)\,]$,
  where $q$ = 1 if a perceived agent carries something, and 1 for landmarks.
  - **Plain B (egocentric):** position $= R(-\theta_i)(p_j - p_i)$.
  - **B + `--ego` (used in every B run here):** position $= (\hat p_i + R(\hat\theta_i)\,r_{ij})/L$, in the global
    frame, using the agent's **own** pose.
- **Own token:** 12 numbers (own velocity in its own frame, held one-hot, touched one-hot). With `--ego`,
  6 more: $p_i/L$, $\cos\theta_i$, $\sin\theta_i$, $p_\text{home}/L$, so 18.

`--ego` assumes each robot knows its own pose in a common frame (motion capture or shared localisation). It
never receives another entity's true position.

#### 3.4 What each method sees when it acts

| | Own state | Others within range | Outside range | Teammates' information |
|---|---|---|---|---|
| A-QMIX | ✓ | ✓ ($M_i$) | ✗ | ✗ |
| A-QMIX-full | ✓ | ✓ | ✓ ($M^{\ast}$) | (sees them directly) |
| COPA | ✓ | ✓ ($M_i$) | ✗ directly; implicitly through $z_i$ | coach strategy $z_i$, computed from the **full state** every 4 steps |
| DyCon A | ✓ | ✓ ($M_i$) | ✗ | neighbours' $c_l$, $\psi_l$, plan rows $L_l[\cdot]$ (radio, ≤ K hops per step) |
| DyCon B + ego | ✓ (+ own pose) | cone tracks | ✗ | same as DyCon A |

**DyCon locality is enforced.** `DyConAgent.forward_step` refuses any input key outside
`LOCAL_KEYS = {o, e, m, c, alive, links, delay}` (mode A) or `{ob_self, ob_tok, ob_mask, c, alive, links, delay}`
(mode B). `tests/test_dycon_leak.py` perturbs every global key and checks that actions, plans and heads stay
bit-identical.

---

### 4. Shared building blocks

#### 4.1 COPA's masked multi-head attention encoder (`copa/modules/attention.py: MHA`)

Used by every agent network (DyCon, A-QMIX, COPA), by COPA's coach and VI network, and by the mixer's
hypernetworks.

**Tokens (mode A).**

$$
x_l = W_a\,[\,o_l;\ c_l - 0.5;\ \mathrm{onehot}(a^{prev}_l)\,]\quad (l = 1..N),\qquad
x_{N+k} = W_e\, e_k\quad (k = 1..8).
$$

**Attention of agent $i$**, with $\tilde x = W_{enc}\,\mathrm{LeakyReLU}(x)$ and $n_h = 4$ heads, each with its
own $W_Q^h, W_K^h, W_V^h \in \mathbb R^{H\times H}$:

$$
\beta^h_{i\cdot} = \frac{\mathrm{softmax}\big(\tilde x_i W_Q^h (\tilde x W_K^h)^\top / \sqrt H\big)\odot M_i}
{\big\lVert \mathrm{softmax}(\cdot)\odot M_i \big\rVert_1},\qquad
\bar x_i = \frac1{n_h}\sum_h \beta^h_{i\cdot}\, \tilde x W_V^h,\qquad
e_i = \mathrm{MLP}_{personal}(\bar x_i)\in\mathbb R^{H}.
$$

Masking then renormalising equals a softmax restricted to the visible tokens. **Invisible tokens get exactly zero
weight**, so $e_i$ depends only on what $i$ sees. A-QMIX-full uses $M^{\ast}$ instead of $M_i$, so every token
counts.

**Mode B (DyCon).** Each agent has its own token set: its own token plus its 14 track tokens, with the own token
always visible. The same MHA then runs over a batch of size $B\cdot N$.

#### 4.2 Monotonic mixer (A-QMIX mixer, `copa/modules/mixer.py: Mixer.forward`)

Used, unchanged, by **DyCon, A-QMIX and A-QMIX-full**. COPA uses the same mixing formula but with weights from
its coach (§6).

Four hypernetworks ($W_1, b_1, w_2, b_2$), each an MHA over the **global state** $(o, e, c)$ with mask $M^{\ast}$
followed by an MLP, output one row $\in\mathbb R^{128}$ per agent. With $\mathcal I$ the active agents and
$q_i = Q_i(\tau_i, a_i)$ the chosen agents' values:

$$
W_1[i] = \mathrm{softmax}(\eta^{W_1}_i),\quad
w_2 = \frac1{|\mathcal I|}\sum_{i\in\mathcal I}\mathrm{softmax}(\eta^{w_2}_i),\quad
b_1 = \frac1{|\mathcal I|}\sum_{i\in\mathcal I}\eta^{b_1}_i,\quad
b_2 = \frac1{128\,|\mathcal I|}\sum_{i\in\mathcal I}\mathbf 1^\top\eta^{b_2}_i,
$$

$$
Q_{tot} = w_2^\top\,\mathrm{ELU}\Big(\sum_{i\in\mathcal I} q_i\, W_1[i] + b_1\Big) + b_2 .
$$

The softmax makes $W_1, w_2 \ge 0$, so $\partial Q_{tot}/\partial q_i \ge 0$ (**monotonic**): each agent can act
greedily on its own $Q_i$. The averaging over active agents makes the mixer independent of the team size.

#### 4.3 TD learning (`dycon/learner.py: loss_terms`, `copa/modules/q_learner.py: update`)

- **Replay:** windows of $T+1 = 5$ consecutive steps, pushed every 4 steps per environment, FIFO buffer of
  $10^5$ windows.
- **Target:** one-step, from target networks refreshed every 200 updates (no double-Q, no terminal mask; windows
  never cross an episode end):

$$
y_t = r_t + \gamma\, \bar Q_{tot}\big(s_{t+1},\ \{\max_a \bar Q_i(\tau_{i,t+1}, a)\}_i\big),\qquad
\mathcal L_{TD} = \frac1{BT}\sum_{b}\sum_{t=0}^{T-1}\big(Q_{tot}(s_t, \mathbf a_t) - y_t\big)^2 .
$$

- **Optimiser:** RMSprop, lr $3\cdot10^{-4}$, $\alpha = 0.99$, $\epsilon = 10^{-5}$, gradient norm clipped at 10.
  Batch 256 windows (COPA: $256\cdot 8/4 = 512$, its own rule).
- **Exploration:** ε-greedy per agent, exponential with horizon $H_s$ (= total steps, or
  `--freeze-schedules-at`):

$$
\varepsilon(t) = \max\big(0.05,\ 0.05^{\,t/H_s}\big)\qquad(1.0 \to 0.05).
$$

- **Training loop:** 8 parallel environments; about one update per 100 environment steps (72 100 updates in
  7.5M steps). Checkpoint and Val every 100k steps.

#### 4.4 The two learners: stock COPA `QLearner` vs DyCon learner (added 2026-12-02)

**Which learner trains what:**
- **Stock COPA `QLearner`** (`copa/modules/q_learner.py`, unmodified, driven by `dycon/baselines.py`): the stock baselines A-QMIX, A-QMIX-full and COPA (`tr_AQMIX*`, `tr_AQF*`, `tr_COPA*`, `+AQMIX_std`, `+COPA_std`).
- **DyCon learner** (`dycon/learner.py`): every DyCon version, and the fair A-QMIX baselines with carried memory (`dycon4/aqmix_comm.py`: `tr_AQ_*`, `tr_AQF_*`, `+AQMIX_memComm`).

**The same in both:**

| What | Value |
|---|---|
| Environment loop, scenarios, joins / leaves, metrics | DyCon's (`dycon/train.py`, `dycon/env/`) |
| Replay | COPA's FIFO buffer, $10^5$ windows of $T+1 = 5$ steps; windows never cross an episode end |
| Target | one-step TD $r_t + \gamma\,\max \bar Q_{tot}(t+1)$, $\gamma = 0.99$, no terminal mask, no double-Q |
| Target networks | refreshed every 200 updates |
| Optimiser | RMSprop, lr $3\cdot10^{-4}$, $\alpha = 0.99$, $\epsilon = 10^{-5}$, gradient norm clipped at 10 |
| Update cadence | one update per 100 environment steps (8 environments), 7.5M steps |
| Exploration | ε-greedy 1.0 → 0.05, exponential over the schedule horizon |
| Mixer | COPA's A-QMIX mixer (hypernetworks on the global state and $M^\ast$) |

**What differs:**

| | Stock `QLearner` | DyCon learner |
|---|---|---|
| **Memory during training** | Every sampled window starts from $h = 0$ (`init_hidden`). `Agent.q` returns the attention feature $e_t$ as the next "hidden state", so the GRU output only feeds the current Q-head: **a one-step memory**. | The carried agent state (GRU $h$, map, plan, ...) at the window start is **stored** in the buffer and **replayed**, so training sees the real episode-long memory. |
| **What is re-run per window step** | The agents (and, for COPA, the coach at the window start and at $T$). | The agent **and all K consensus rounds** with the messages of the window, including delayed ones (the two steps before it are stored). |
| **Batch** | A-QMIX: 256 windows; COPA: $256\cdot 8/4 = 512$ (its own rule, `assumptions.copa_batch_adjustment`). | 256 windows. |
| **Losses** | $\mathcal L_{TD}$; COPA adds its VI term and trains the coach through the TD loss. | $\mathcal L_{TD}$ + the plan losses ($\mathcal L_{acc}$, $\mathcal L_{MI}$, $\mathcal L_{coh}$, v4's $\mathcal L_{job}$, ...); for the fair A-QMIX baselines all of them are off: $\mathcal L = \mathcal L_{TD}$. |
| **Optimisers** | One for agents + mixer; COPA a second one for the coach. | One for everything. |
| **Why both exist** | The stock baselines must stay exactly COPA's code. | Only it can train a carried memory and the consensus. |

**Measured effect on A-QMIX (S5).** The same A-QMIX network, with the memory carried, in the DyCon learner (`tr_AQ_gru`: 109.1 ± 5.1, 5 seeds), against stock A-QMIX in its own learner (`tr_AQMIX1`: 113.8 ± 14.0, 10 seeds):
- the difference is −4.6, p = 0.37 (Welch);
- **the learner changes A-QMIX's result by less than the seed noise**, so comparisons across the two learners are fair at the current precision;
- the stock baselines are still trained in their own learner, as asked ("standard A-QMIX in the standard A-QMIX trainer").

---

### 5. A-QMIX and A-QMIX-full (baselines)

Code: COPA's `Agent` + `QLearner` (method strings `aqmix`, `aqmix+full`), run through `dycon/baselines.py`.

$$
e_i = \mathrm{MHA}(x, M_i)\ \ (\text{A-QMIX})\quad\text{or}\quad \mathrm{MHA}(x, M^{\ast})\ \ (\text{A-QMIX-full}),\qquad
g_i = \mathrm{GRU}(e_i,\ \hat g_i),\qquad
Q_i(\cdot) = \mathrm{MLP}(g_i)\in\mathbb R^{5}.
$$

- **Loss:** $\mathcal L_{TD}$ only (§4.3), with the A-QMIX mixer (§4.2).
- **No communication.** A-QMIX-full has no communication either, but it sees every entity, which makes it an
  **observability oracle**: the upper bound for "same network, perfect information".
- **Memory detail (upstream COPA).** `Agent.q()` returns the attention feature, not the GRU output, as the next
  hidden state. So $\hat g_i = e_{i,t-1}$: the GRU input carries **one step of memory**, and the window unroll in
  training starts from zero. DyCon carries its real GRU state (§7.4). This is a difference between DyCon and
  A-QMIX that is not the consensus (§10.2).
- **Size:** agent 383k parameters, mixer 998k.

---

### 6. COPA (coach-player baseline)

Code: `copa/modules/coach.py`, `q_learner.py`, method string `aqmix+coach+vi`.

**Coach** (sees the full state with $M^{\ast}$, tokens $[o_j; c_j]$ and $e_k$):

$$
h^c_i = \mathrm{MHA}_{coach}(x, M^{\ast})_i,\qquad
\mu_i = W_\mu h^c_i,\quad \log\sigma_i^2 = \mathrm{clip}(W_\sigma h^c_i, -10, 0),\qquad
z_i \sim \mathcal N(\mu_i, \sigma_i^2)\in\mathbb R^{128}.
$$

- **Schedule:** $z$ is recomputed **every 4 steps** and broadcast to all active agents. Training samples $z$;
  evaluation uses $z_i = \mu_i$.
- **Agent:** $Q_i = \mathrm{MLP}([\,g_i;\ z_i\,])$, with $g_i$ as in A-QMIX (local view $M_i$).
- **Mixer:** the mixing formula of §4.2, but the four weight rows are MLPs of the coach features $h^c_i$
  (`Mixer.coach_forward`) instead of the HyperNet MHA.

**VI regulariser.** A posterior $q_\xi(z\mid\tau_i)$, Gaussian, from agent $i$'s own observations and actions over
the window (the first step uses the full mask), must recover the strategy it was given:

$$
\mathcal L_{VI} = -\,\mathbb E_i \sum_{t=0}^{T-2}\log q_{\xi,t}(z_{i,t_0}\mid\tau_{i,0..t}),\qquad
\mathcal L_{COPA} = \mathcal L_{TD} + \lambda_{VI}\,\mathcal L_{VI} - \frac{\lambda_{VI}}{10}\, \mathcal H\big(\mathcal N(\mu, \sigma^2)\big),
\quad \lambda_{VI} = 10^{-3}.
$$

- **Optimisers:** two RMSprop optimisers (agent + mixer; coach + VI), each clipped at 10.
- **Communication (M7):** the coach downlink is $n_t(1 + 128)$ floats every 4 steps, measured at 658 bytes/step
  on S5.
- **Size:** agent 399k, mixer 132k, coach 250k, VI 283k parameters.

COPA is the **centralised-information upper bound**: the coach knows where every resource and the invader are,
and every agent's skills, and it tells each agent what to do every 4 steps.

---

### 7. DyCon (decentralised consensus)

Code: `dycon/modules/agent.py: DyConAgent.forward_step`, `dycon/modules/consensus.py: PlanConsensus`.
One call is one decision step of all agents. Parameters are shared by all agents.

#### 7.1 The idea

Each agent $i$ keeps **its own copy** of the whole plan matrix

$$
L_i \in \mathbb R^{N\times m}, \qquad \text{row } j = \text{agent $i$'s belief about agent $j$'s role logits}.
$$

The agents exchange their copies with their radio neighbours for $K = 3$ rounds per step and average them with
learned attention weights. Copies of the **same row** held by different agents converge; different rows stay
different, because each row describes a different agent. Agent $i$ then acts on its own row, the role
distribution $z_i = \mathrm{softmax}(L_i[i]/T_r)$.

This replaces COPA's coach: no agent ever sees the global state.

#### 7.2 Step 1: encode and summarise

$$
e_i = \mathrm{MHA}(x, M_i)\ \ (\S 4.1),\qquad \psi_i = W_\psi\, e_i \in \mathbb R^{8}.
$$

$\psi_i$ is a learned 8-number summary of what $i$ observes. It is the only observation content that is ever sent.

With **`--invader-psi`** (OPM runs), $\psi_i$ is extended with an invader report
$r_i = (\text{seen},\ x,\ y,\ \text{age}/10)$:

$$
\psi_i = [\,W_\psi e_i;\ r_i\,]\in\mathbb R^{12}.
$$

- **Mode A:** seen $= M_i[N{+}7]$, $(x, y)$ the invader's position, age 0.
- **Mode B + ego:** taken from the invader track, with its age.
- **Relay:** in each round the agent adopts the freshest report received directly (age + delay/10) if it is
  fresher than its own, so the report travels up to $K$ hops per step.
- **No memory across steps.**

#### 7.3 Step 2: messages, channel and bookkeeping

In every round $k$, agent $l$ broadcasts

$$
\mu^{(k)}_l = \big(\, l,\ c_l,\ \psi_l,\ \{L^{(k)}_l[j],\ \mathrm{age}_l[j] : j\in S_l\},\ \mathrm{alive}_l\,\big),
$$

where $S_l$ is the set of rows $l$ currently holds. Agent $i$ receives $\mu^{(k)}_l$ from step $t-d$ iff
$\mathrm{link}^{(k)}[i,l] = 1$ and $l$ was active when sending (`select_inbox`).

At the start of the step (`prepare`):
- the ages of all held rows grow by 1;
- the own row is always held with age 0, and the own $(c_i, \psi_i)$ is cached;
- an agent that just joined, or left, starts from an empty copy.

#### 7.4 Step 3: initial plan (`initial_plan`)

For every row $j$ whose $(c_j, \psi_j)$ agent $i$ has received **directly** (cached), the plan mixes the previous
step's result with a fresh learned proposal:

$$
L^{(0)}_i[j] = \alpha\, L^{(K,\,t-1)}_i[j] + (1-\alpha)\, g_\theta\big(e_i,\ c_j,\ \psi_j\big),\qquad \alpha = 0.7 .
$$

Rows known only through relays keep their previous logits. $g_\theta$ is a 2-layer MLP,
$\mathbb R^{128+4+8}\to\mathbb R^{3}$.

#### 7.5 Step 4: K consensus rounds (`round`)

**Attention of receiver $i$ over sender $l$** (query from what $i$ sees, key from what $l$ reports; 4 heads,
$d_k = 32$):

$$
s^h_{il} = \frac{(W^h_q e_i)^\top\, W^h_k [c_l; \psi_l]}{\sqrt{d_k}},\qquad
\mathcal M_{ilj} = \mathrm{link}^{(k)}[i,l]\cdot \mathrm{alive}_l \cdot \mathbb 1[j\in S_l],
$$

$$
w_{ilj} = \frac1{n_h}\sum_h \frac{\exp(s^h_{il})\,\mathcal M_{ilj}}{\sum_{l'}\exp(s^h_{il'})\,\mathcal M_{il'j}},\qquad
\bar L_i[j] = \sum_l w_{ilj}\, L^{(k)}_l[j].
$$

The weights are renormalised **per row** over the neighbours that hold row $j$.

**Update of every row $j$ that somebody sent** ($h_{ij} = 1$):

$$
L^{(k+1)}_i[j] = (1-\varepsilon)\, B_i[j] + \varepsilon\, \bar L_i[j],\qquad
B_i[j] =
\begin{cases}
L^{(k)}_i[j] & \text{row already held}\\
0 & \text{new row, heard directly from $j$ (null logits, brief)}\\
\bar L_i[j] & \text{new row, heard only through a relay (weighted average)}
\end{cases}
$$

Rows nobody sent are unchanged. Then the **own row** gets local evidence in every round:

$$
L^{(k+1)}_i[i] \mathrel{+}= \varepsilon_{loc}\, f_{loc}(e_i),\qquad \varepsilon = \varepsilon_{loc} = 0.5 .
$$

**Ages and expiry.**
- A direct message from $j$ resets $\mathrm{age}_i[j] = 0$.
- A relayed copy gives $\mathrm{age}_i[j] = \min(\mathrm{age}_i[j],\ \min_l \mathrm{age}_l[j] + 1)$.
- After the K rounds, a row with $\mathrm{age} > \tau_{exp} = 3$ is dropped (`expire`). This is how a leaver
  disappears.

**Joiner.** A new agent starts its GRU from its neighbours' summaries (`join_hidden`), using the round-0
attention weights:

$$
h^0_i = \phi_w\Big(\sum_l w_{il}\,\psi_l\Big).
$$

**Everything is differentiable.** The TD gradient flows through all K rounds into $W_q, W_k, g_\theta, f_{loc}$,
$W_\psi$ and the encoder, both the receiver's and, through $\psi_l$ and $L_l$, the sender's.

#### 7.6 Step 5: plan, role, memory and action

$$
P_i[j] = \mathrm{softmax}\big(L^{(K)}_i[j]\,/\,T_r\big),\qquad z_i = P_i[i]\in\Delta^{m},\qquad
T_r(t) = 1.0 - 0.7\,\min(1, t/H_s),
$$

$$
h_i = \mathrm{GRU}\big(h^{prev}_i,\ [\,e_i;\ \mathrm{onehot}(a^{prev}_i);\ z^{prev}_i\,]\big)\quad(\text{carried across steps}),
$$

$$
Q_i(\cdot) = W_2\,\mathrm{ReLU}\Big(W_1[\,h_i;\ z_i;\ c_i - 0.5\,] + b_1\ \underbrace{+\ W_{ctx}\,\kappa_i}_{\text{q-read-}\psi}\ \underbrace{+\ W_{inv}\,u_i}_{\text{invader-}\psi}\Big) + b_2 .
$$

- **ψ read** (`--q-read-psi`, on in the new training, `dycon/modules/inbox_read.py`). An attention from $h_i$
  over the senders heard this step:
  $\kappa_i = \sum_l \beta_{il}\, W_v[c_l;\psi_l]$, with $\beta$ = masked softmax of
  $(W_q h_i)^\top W_k[c_l;\psi_l]$, 4 heads, $\kappa_i\in\mathbb R^{32}$, and $\kappa_i = 0$ if nobody was heard.
  **This lets a teammate's observation summary reach the action directly**, not only as a change of role.
- **Invader term** (`--invader-psi`): $u_i = [\,\text{seen};\ (x,y) - p_i;\ \text{age}\,]$, with no bias, so an
  agent with no report gets the plain Q-head.
- **Reconnection rule** (default `rule`, execution only, mode A only). If agent $i$ has heard nothing for more
  than 3 steps:
  $Q_i(a) \mathrel{+}= 0.5\,(\max Q_i - \min Q_i)\cos\angle(u_a,\ -p_i)$, i.e. it is steered home.

**Size:** agent 443k (old) / 452k (new) parameters, mixer 998k (the same A-QMIX mixer), role posterior 350k.

#### 7.7 Loss (`dycon/learner.py`, `dycon/modules/losses.py`)

The learner re-runs **all K rounds of every step of the window** from the stored state at the window start
(plan copies, ages, caches, $h$, $z^{prev}$) and the stored messages of the 2 previous steps (for the delay).

$$
\boxed{\ \mathcal L = \mathcal L_{TD} + \lambda_a \mathcal L_{acc} + \lambda_m \mathcal L_{MI} + \lambda_c \mathcal L_{coh}
+ \lambda_{bal}\mathcal L_{bal}
+ w(t)\big(\lambda_{div}\mathcal L_{div} + \lambda_{cap}\mathcal L_{cap}\big)\ }
\qquad(+\ \lambda_t \mathcal L_{target},\ \text{diagnostic head only})
$$

| Term | Definition | Weight | Old | New |
|---|---|---|---|---|
| $\mathcal L_{TD}$ | §4.3, with the A-QMIX mixer on the global state | 1 | ✓ | ✓ |
| $\mathcal L_{acc}$ (agreement) | mean over connected pairs $(i,l)\in G_t$ and rows $j$ held by both of $\mathrm{JS}(P_i[j]\,\Vert\,P_l[j])$ | $\lambda_a = 0.01$ | ✓ | ✓ |
| $\mathcal L_{MI}$ (role ↔ behaviour) | $-\log q_\phi(\hat z_i\mid o_{i,t+1..t+4}, a_{i,t+1..t+4}) - \eta_H\,\mathcal H(z_i)$, with $\hat z_i$ = straight-through Gumbel one-hot of $L_i[i]/T_r$; $q_\phi$ = MHA + GRU on $i$'s own window; $\eta_H = 0.1$ | $\lambda_m = 0.001$ | ✓ | ✓ |
| $\mathcal L_{coh}$ (role stability) | mean of $(1-\chi_{i,t})\,\mathrm{KL}(z_{i,t}\Vert z_{i,t-1})$; $\chi = 1$ for 4 steps after a join/leave (**new:** also at the step $i$ picks up or delivers) | $\lambda_c = 0.01$ | ✓ | ✓ (+ reset) |
| $\mathcal L_{bal}$ (team spread) | $-\mathcal H\big(\tfrac1{n}\sum_i z_i\big)$ at the window start | $\lambda_{bal} = 0.01$ | ✓ | ✓ |
| $\mathcal L_{div}$ (complementarity) | $\operatorname{mean}_{i,\,j\neq l}\max(0, \langle R_i[j], R_i[l]\rangle - \tau)$, with $R = \mathrm{onehot}(\arg\max P) - \mathrm{sg}(P) + P$ (straight-through), $\tau = 0$; only at steps with an active invader | $\lambda_{div} = 0.087$ (A) / 0.10 (B) | – | ✓ |
| $\mathcal L_{cap}$ (capacity) | $\operatorname{mean}_i\sum_r \max\big(0,\ \sum_j R_i[j,r] - \lceil 0.5\, n_i\rceil\big)^2$, same gate | $\lambda_{cap} = 0.024$ (A) / 0.029 (B) | – | ✓ |
| $w(t)$ | warm-up $\min(1,\ t/(0.25\cdot\text{total steps}))$ | | – | ✓ |
| $\mathcal L_{target}$ | cross-entropy of a read-only colour head on $\mathrm{sg}([h_i; z_i; c_i])$ | $\lambda_t = 0.01$ | ✓ | ✓ |

$\mathcal L_{MI} + \mathcal L_{bal}$ together form the mutual information
$\mathcal H(\text{role}) - \mathcal H(\text{role}\mid\text{trajectory})$. The invader gate uses the global
mask $M^{\ast}$, inside the loss only (CTDE).

#### 7.8 Communication cost (metric M7, `dycon/comm.py: message_bytes`)

$$
\text{M7} = 4\ \text{bytes}\cdot K\cdot \sum_{i\in\mathcal I}\big(1 + d_c + d_\psi + m\,\lvert S_i\rvert\big)\quad(+\ 1\ \text{byte per row for the relayed age}).
$$

With 5 agents each holding 5 rows: $4\cdot 3\cdot 5\cdot(1+4+8+15) = 1680$ B/step. Measured on S5: **1638 B/step**
(+72 B of ages), and 1887 B/step with the invader report. That is 15 messages per step, against COPA's 658 B/step
downlink and A-QMIX's 0.

---

### 8. Old vs new DyCon training

Both use the same agent architecture (§7), the same environment, 7.5M steps, the same schedules and the same
defaults otherwise. `--legacy` (`scripts/dycon_train_old.sh`, `dycon/config.py: apply_legacy`) gives the old
training.

| | **Old** (`--legacy`) | **New** (default since 2026-11-21) |
|---|---|---|
| $\mathcal L_{div}$, $\mathcal L_{cap}$ (sharp, invader-gated, warmed up) | off (not computed) | on, weights calibrated per mode |
| $\mathcal L_{ent}$ | off | off (weight 0) |
| ψ read by the Q-head (`q_read_psi`) | **off** | **on** |
| Coherence reset at pick-up / delivery | off | on |
| Role statistics, gradient ratios, plan guard | not computed | logged |
| $\mathcal L_{TD}, \mathcal L_{acc}, \mathcal L_{MI}, \mathcal L_{coh}, \mathcal L_{bal}, \mathcal L_{target}$, reconnection rule | on | on |
| Speed (6 seeds at once) | ≈ 410 steps/s per seed | ≈ 270 steps/s per seed |

**Variants built on top:**
- **`--invader-psi`** (old + invader in ψ = `scripts/dycon_train_OPM.sh`, "OPM"): §7.2 and §7.6.
- **`--freeze-schedules-at S`**: ε and $T_r$ reach their final values at $S$ and stay there. In the new
  training, the plan-loss warm-up still follows the total steps.

---

### 9. Mode A vs mode B

#### 9.1 Differences

| | Mode A | Mode B + ego |
|---|---|---|
| Sensor | disc, radius 0.65 m, 360°, exact, instant | cone 120° × 1.126 m (same area), heading = velocity |
| Noise | none | $p_d \sim U(0.7,1)$, $\sigma\sim U(0, 0.33\ \text{m})$, delay 1–2 steps (per episode) |
| Memory in the input | none (forgotten as soon as out of range) | tracks with an age, up to 5 steps |
| Frame | global | global, through the agent's own pose |
| Consensus and ψ | identical | identical (ψ comparable across agents thanks to ego) |
| Reconnection rule | active | inactive (`D_rally_frac` = 0) |
| Baselines | A-QMIX, A-QMIX-full, COPA | **none** (COPA's encoder is mode A only) |

#### 9.2 Mode B results (S5, mean ± std over 3 seeds)

| DyCon variant | Reward | Defence success | Defences won / lost | Resources | Deliveries |
|---|---|---|---|---|---|
| new (`tr_Bego2`) | 124.3 ± 1.5 | 0.546 | 3.27 / 2.56 | 18.57 | 16.72 |
| old (`tr_Bego_old`) | 123.6 ± 3.2 | 0.520 | 3.06 / 2.69 | 18.65 | 16.85 |
| old + invader ψ (`tr_Bego_old2_OPM`) | 121.1 ± 2.4 | 0.532 | 3.10 / 2.61 | 18.66 | 16.81 |

All three are within noise of each other (new vs old p = 0.76; OPM vs old p = 0.33).

#### 9.3 Why mode B defends badly

| Failed defences per episode | Unseen | Seen, nobody chased | Seen and chased |
|---|---|---|---|
| Mode A, DyCon new | 0.70 | 0.004 | 1.09 |
| Mode B, DyCon new | **0.09** | 0.012 | **2.46** |

In mode B the invader is almost always sensed: the cone is longer than the disc (0.35 vs 0.2 sim) and sweeps as
the agent moves. But after it is sensed it is caught only 55 % of the time, against 79 % in mode A. The likely
reason is the 1–2 step perception delay. The invader moves 0.05 sim per step, so the reported position lags by
0.05–0.10, which is the size of the catch distance (0.08). On top of that come the frozen track positions and
the heading flips (3.5 % of steps). Mode B compensates with slightly more collection (18.6 vs 18.1 resources), so
its reward ends up level with mode A's.

---

### 10. The role of the consensus (focus)

#### 10.1 Information flow

| | Global state at execution | Who decides "who does what" | How a teammate's knowledge reaches me | Bandwidth |
|---|---|---|---|---|
| A-QMIX | ✗ | each agent alone, from its own view | not at all (only if I see the teammate) | 0 |
| A-QMIX-full | ✓ (oracle) | each agent alone, seeing everything | I see it myself | 0 |
| COPA | coach only | the coach, every 4 steps, from the full state | through the coach's $z_i$ | 658 B/step, one-way, perfect radio |
| DyCon | ✗ | **agreed by the team**: K rounds of attention-weighted averaging of plan copies | $\psi_l$ (8 numbers) and plan rows, ≤ K hops/step, lossy, delayed; read by the plan (old) or by the plan and the Q-head (new) | 1638 B/step, two-way, lossy |

The consensus is meant to deliver what COPA's coach delivers, a coordinated assignment, without anyone holding
the global state.

#### 10.2 DyCon vs A-QMIX: the controlled comparison

A-QMIX is DyCon's natural reference. Both use the **same encoder** (COPA's MHA with the local mask, identical in
mode A), the **same mixer class** with the global state during training, the same TD target, the same replay
windows, optimiser, batch size, environment, scenarios and seeds. A-QMIX has **no communication**.

But DyCon differs from A-QMIX in more than the consensus:

| Difference | Belongs to the consensus? |
|---|---|
| plan copies, K rounds, $z_i$ in the Q-head; $\mathcal L_{acc}$, $\mathcal L_{MI}$, $\mathcal L_{coh}$, $\mathcal L_{bal}$ (+ $\mathcal L_{div}$, $\mathcal L_{cap}$ in the new training) | yes |
| ψ sent; ψ read by the Q-head (new) | it is communication, but not consensus |
| real GRU state carried across steps and from the stored window start (A-QMIX: one step of memory, §5) | **no** |
| reconnection rule (steer home when isolated) | **no** |
| colour diagnostic head | no (read-only, no effect on the policy) |

So "DyCon − A-QMIX" measures the whole package, not the consensus alone. The clean ablation, DyCon with
`--K 0` (no messages, no rounds; everything else equal), has **not been run yet** (§14.4).

#### 10.3 What the S5 numbers say (mode A)

| | A-QMIX | DyCon old | DyCon old + inv. ψ | DyCon new |
|---|---|---|---|---|
| Reward | 115.4 ± 15.2 | 117.7 ± 5.3 | 120.0 ± 10.7 | **126.9 ± 4.3** |
| vs A-QMIX (Welch p) | – | +2.3 (0.83) | +4.6 (0.69) | **+11.4 (0.32)** |
| Resources collected | 16.32 | 16.86 | 15.85 | **18.11** |
| Mean skill per pick-up | 0.564 | 0.560 | **0.600** | 0.554 |
| Deliveries | 14.82 | 15.20 | 14.43 | **16.43** |
| Defences won / lost | 4.09 / 1.96 | 4.03 / 2.00 | 4.34 / 1.74 | 4.31 / 1.79 |
| Defence success | 0.664 | 0.657 | 0.702 | 0.695 |
| Breaches never seen | 0.85 | 0.88 | 0.66 | 0.70 |
| Success once seen | 0.775 | 0.771 | 0.790 | 0.788 |
| Seed std of reward | **15.2** | 5.3 | 10.7 | **4.3** |

**Reading it.**
- **Where the new training gains over A-QMIX:** mostly **throughput**. It collects +1.8 resources and makes
  +1.6 deliveries per episode, at the same skill per pick-up, so it is more efficient, not more selective. On
  top of that come fewer unseen breaches (−0.15) and slightly more catches.
- **What the old training changes:** almost nothing on average.
- **What the invader-in-ψ changes:** it raises the skill per pick-up and the defence (one seed, §12.3) but
  collects less.
- **Once an invader is seen, all four catch it equally well** (0.77–0.79). The consensus does not make the
  chase better; the differences come from what happens before.
- **Stability:** every DyCon variant has 1.4–3.5× less seed spread than A-QMIX.

#### 10.4 The key observation: in the new training the role plan is uniform

Mean over the last 1M training steps (`metrics.csv`) and over S5:

| | Role entropy $\mathcal H(z_i)$ (max ln 3 = 1.099) | Plan entropy / ln 3 | Team role entropy | $\mathcal L_{acc}$ (JS) | M3 conflicts (S5) | Role spread (Val) |
|---|---|---|---|---|---|---|
| DyCon old A | **0.075** | – | 0.575 | 0.065 | 0.126 | 0.56 |
| DyCon old + ψ A | 0.070 | – | 0.551 | 0.057 | 0.093 | 0.53 |
| DyCon new A | **1.09** | **0.996** | 1.10 | 0.0006 | 0.046 | 0.26 |
| DyCon new + ψ, frozen at 5M, A | 1.08 | 0.993 | 1.09 | 0.001 | – | 0.34 |
| DyCon new B + ego | 1.10 | 1.00 | 1.10 | ≈ 0 | 0.019 | 0.11 |
| DyCon old B + ego | 0.176 | – | 0.888 | 0.038 | 0.116 | 0.82 |

Per seed and over time, in 1.5M-step bins, the role entropy is:
- **new A, B and new + ψ:** 1.10 in every bin and every seed (best case 1.05, seed 1003 of new + ψ);
- **old:** 1.0 → 0.4 → 0.2 → 0.1 → 0.07.

**What this means.**
1. **In the new training, $z_i \approx (\tfrac13,\tfrac13,\tfrac13)$ for every agent at every step.** The role
   input of the Q-head is a constant, $\mathcal L_{acc}$ is trivially 0 because uniform copies always agree,
   $\mathcal L_{MI}$ sits at its trivial value ($\ln 3 - 0.1\ln 3 = 0.989$, logged 0.989), and $\mathcal L_{bal}$ is
   at its minimum ($-\ln 3$). **The plan consensus runs but carries no information.**
2. **Yet the new training is the best DyCon in mode A** (+9.2 over old, p = 0.085). Its gain must come from what
   still flows: **ψ through the Q-head read** (a teammate's 8-number summary reaches the action), plus the other
   new pieces (coherence reset, the plan losses' gradient on the shared encoder through $g_\theta$ and $f_{loc}$).
   These are not separated yet (§14.4).
3. **In the old training the plans are sharp, but the roles are similar across the team** (team entropy 0.58 of
   1.10, M3 conflicts 13 %), and the result equals A-QMIX. A sharp but uncoordinated role is a per-agent mode
   switch, not a division of labour.
4. **Possible reasons for the collapse** (hypotheses, not tested):
   - several terms are minimised by uniform rows: $\mathcal L_{bal}$ (maximal team entropy), the $-\eta_H \mathcal H$
     part of $\mathcal L_{MI}$, and $\mathcal L_{acc}$ (agreement is free);
   - the sharp $\mathcal L_{div}$ / $\mathcal L_{cap}$ have per-unit gradients 280–6700 × that of $\mathcal L_{TD}$ on
     the plan head (calibration notes in `dycon.yaml`), so they dominate any TD signal there, and their
     straight-through gradient around a uniform row has no preferred direction;
   - with the ψ read, the Q-head has a direct channel for teammate information, so the TD loss no longer needs the
     plan.

**Conclusion so far: no run yet shows a benefit from role agreement itself.** The benefit DyCon shows over
A-QMIX in the new training is consistent with **communicating observation summaries (ψ)**. The consensus
machinery is what carries ψ (in the messages and in the attention keys), but its output, the plan, is unused.

#### 10.5 What separates DyCon from COPA / A-QMIX-full

Reward decomposition on S5 (pick-up reward = reward − deliveries − 4·(caught − breached)):

| | Reward | Pick-up reward | Resources | **Skill / pick-up** | Defence net | **Unseen breaches** | Success once seen |
|---|---|---|---|---|---|---|---|
| COPA | 168.2 | 130.0 | 19.95 | **0.651** | +20.3 | **0.17** | **0.907** |
| A-QMIX-full | 154.4 | 124.1 | 19.72 | **0.629** | +12.7 | **0.00** | 0.750 |
| DyCon new | 126.9 | 100.3 | 18.11 | 0.554 | +10.1 | 0.70 | 0.788 |
| A-QMIX | 115.4 | 92.1 | 16.32 | 0.564 | +8.5 | 0.85 | 0.775 |

The gap DyCon → COPA (+41, p = 0.044) breaks down as:
- **choosing the right colour, about +18.** With the same number of pick-ups, a mean skill of 0.65 instead of
  0.55 is worth +1 point per pick-up. The global methods see every resource and every skill, so they send each
  robot to the colour it is good at. A local agent picks what is nearby.
- **more pick-ups, about +12** (19.9 vs 18.1, at 6.5 points each).
- **deliveries, about +1.5.**
- **defence, about +10.** COPA's coach sees the invader the moment it spawns and sends someone, so only 0.17
  breaches per episode were never seen, against 0.70. A-QMIX-full sees it too (0 unseen) but chases worse
  (0.75 success), because it has no coordinator.

Both levers are **information about things nobody on the team is looking at**: resource positions and colours
far away, and the invader at the edge of the map. DyCon's messages can carry this only if $\psi$ learns to encode
it in 8 numbers. Its coverage is also limited by where the agents are: the invader appears at radius ≈ 1–1.4
while the agents work in the resource ring (0.4–0.95).

---

### 11. Evaluation protocol

| | Val (`val35`) | Test (S3, S4, **S5**, D3→5, D5→3, Dvar) |
|---|---|---|
| Purpose | choose the checkpoint (`best_val`) | report |
| Episodes | 200 stored | 1000 stored per set |
| Teams | 3–5 fixed | see §2.5 |
| Characteristics | training values | unseen test ranges |
| When | every 100k steps, background process | once, after training |
| Policy | greedy (ε = 0), $T_r = 0.3$, COPA with $z = \mu$ | same |

- **Metrics** (`docs/eval_metrics.md`):
  - reward M1;
  - defences succeeded / failed;
  - defence success rate (per episode; pooled also stored);
  - resources collected; deliveries;
  - the failed-defence split (unseen / seen but not chased / seen and chased) and the success rate once seen.
- **Per-seed statistics:** mean, std, standard error (≈ 1 reward point with 1000 episodes), median, min, max,
  and a 95 % bootstrap CI (10 000 resamples, seed 0).
- **Over seeds:** mean ± std (ddof 1) of the per-seed means. Seed-to-seed variation (std 4–18) is far larger than
  the per-seed error (≈ 1), so **the number of seeds is what limits every comparison**.
- **Val vs S5.** Val has smaller teams (3–5) and the discrete training skills, so its rewards are lower (≈ 100
  vs ≈ 125). The rankings also differ. For example, old + ψ in mode A is the best on Val (115.7 at the end) but
  third on S5 (120.0, behind new 126.9). Only S5 should be reported.
- Only S5 has been evaluated so far. The dynamic sets (D3→5, D5→3, Dvar), where team changes test the join /
  leave protocol, have not been run on the current models.

---

### 12. Current results

#### 12.1 S5, mode A (best-on-Val checkpoint, 3 seeds: 1001 / 1003 / 1005)

| Run | Method | Reward per seed | Mean ± std | Defence success | Resources | Deliveries |
|---|---|---|---|---|---|---|
| `tr_COPA1` | COPA | 164.3 / 153.6 / 186.7 | **168.2 ± 16.9** | 0.882 | 19.95 | 17.96 |
| `tr_AQF1` | A-QMIX-full | 172.5 / 154.4 / 136.5 | 154.4 ± 18.0 | 0.750 | 19.72 | 17.67 |
| `tr_A2` | DyCon new | 123.3 / 131.7 / 125.6 | 126.9 ± 4.3 | 0.695 | 18.11 | 16.43 |
| `tr_A_old2_OPM` | DyCon old + inv. ψ | 112.5 / 132.3 / 115.4 | 120.0 ± 10.7 | 0.702 | 15.85 | 14.43 |
| `tr_A_old1` | DyCon old | 115.7 / 123.7 / 113.7 | 117.7 ± 5.3 | 0.657 | 16.86 | 15.20 |
| `tr_AQMIX1` | A-QMIX | 129.4 / 117.6 / 99.2 | 115.4 ± 15.2 | 0.664 | 16.32 | 14.82 |

Significance (Welch, 3 vs 3 seeds):

| Comparison | Difference | p |
|---|---|---|
| A-QMIX-full − A-QMIX (value of full observation) | +39.0 | 0.047 |
| COPA − DyCon new | +41.4 | 0.044 |
| A-QMIX-full − DyCon new | +27.6 | 0.11 |
| DyCon new − DyCon old | +9.2 | 0.085 |
| DyCon new − A-QMIX | +11.4 | 0.32 |
| DyCon old + ψ − DyCon old | +2.3 | 0.76 |

#### 12.2 Val curves (mean over seeds; ±300k window around each point)

| Run | 1M | 2.5M | 5M | 6M | 7M | 7.5M | Best per seed |
|---|---|---|---|---|---|---|---|
| COPA | 50.0 | 106.5 | 145.0 | 151.8 | 155.1 | 155.9 | 162 / 147 / 173 |
| A-QMIX-full | 5.5 | 59.3 | 121.3 | 130.4 | 134.5 | 137.3 | 160 / 142 / 126 |
| A-QMIX | 27.0 | 65.7 | 85.4 | 86.5 | 92.6 | 94.4 | 118 / 98 / 82 |
| DyCon new A | 38.3 | 75.5 | 96.7 | 100.4 | 105.1 | 106.2 | 104 / 115 / 107 |
| DyCon old A | 29.3 | 65.7 | 88.9 | 94.0 | 98.6 | 98.6 | 99 / 114 / 99 |
| DyCon old + ψ A | 30.5 | 70.2 | 94.7 | 105.5 | 113.7 | 115.7 | 95 / 139 / 121 |
| DyCon new + ψ, frozen 5M, A | 37.0 | 80.2 | 100.6 | 104.8 | 109.4 | 111.1 | 106 / 138 / 103 |
| DyCon old, frozen 5M, A (running) | 39.7 | 72.9 | – | – | – | – | at 3.1M |
| DyCon new B | 8.9 | 81.5 | 99.7 | 101.9 | 103.1 | 105.2 | 108 / 107 / 111 |
| DyCon old B | 5.0 | 77.5 | 100.0 | 100.9 | 102.2 | 103.8 | 110 / 103 / 107 |
| DyCon old + ψ B | 11.3 | 66.3 | 93.6 | 96.8 | 99.0 | 99.5 | 106 / 102 / 104 |
| DyCon new + ψ, frozen 5M, B (seed 1005 running) | 10.2 | 72.6 | 97.7 | 99.5 | 99.8 | 100.8 | 107 / 103 / (106) |

**Observations.**
- Most runs are still rising at 7.5M. Old + ψ (A) gains the most after 5M (+21).
- DyCon learns fastest early among the decentralised methods. At 1M it is far ahead of A-QMIX-full (38 vs 5.5),
  and at 2.5M it is still ahead of A-QMIX (75.5 vs 65.7) and A-QMIX-full (59.3). A-QMIX-full overtakes it
  before 5M.
- In mode B, every variant is ≈ 100–105 from 5M on.
- The best seed in mode A is 1003 for every DyCon variant (but not for COPA).

#### 12.3 The seed-1003 effect in old + invader ψ

| Seed | Reward | Defence success | Won / lost | Unseen breaches | Success once seen | Resources |
|---|---|---|---|---|---|---|
| 1001 | 112.5 | 0.640 | 3.89 / 2.08 | 0.87 | 0.753 | 16.54 |
| **1003** | **132.3** | **0.800** | **5.13 / 1.21** | **0.38** | **0.853** | 15.77 |
| 1005 | 115.4 | 0.666 | 4.00 / 1.92 | 0.74 | 0.763 | 15.25 |

- Seed 1003 learned a **defending team**. It lost 30–40 % fewer invaders than any other DyCon model (1.21 per
  episode against 1.76–2.08), and its
  unseen breaches halved, which means agents positioned themselves to spot the invader. It gave up about one
  delivery per episode to do this.
- The other two seeds behave like the old training.
- All three seeds weight the invader input strongly: the norms of the Q-head's invader columns are 3–4, against
  a mean input column norm of 1.2–1.6. So the difference is in the strategy found, not in whether the input is
  used.
- The defending strategy requires several agents to move together. It appears in only one of three seeds, so its
  discovery is the bottleneck.
- Seed 1003 is the best seed of every DyCon variant (not of COPA). So part of the effect is the seed itself
  (initialisation and training-scenario stream).

#### 12.4 Frozen schedules (ε and $T_r$ end at 5M, total 7.5M)

- **New + ψ (`tr_A_f5Mpsi`, mode A):**
  - Val at 7.5M: 111.1 (seeds 105.9 / 137.5 / 102.8 best), against 106.2 for `tr_A2`.
  - It changes two things at once (freeze + invader ψ), and the gain is carried by seed 1003 alone.
  - The plan stays uniform (§10.4).
  - Not evaluated on S5 yet.
- **New + ψ, mode B (`tr_Bego_f5Mpsi`):** 100.8 at 7.5M against 105.2. Seed 1005 is still training.
- **Old, mode A (`tr_A_old_f5M`):** at 3.1M. Val at 2.5M is 72.9, against 65.7 for the unfrozen old run, as
  expected with lower ε earlier. Its decisive phase (5M → 7.5M at final ε) is still to come.

---

### 13. Training cost

**Hardware:** one RTX 5090 (32 GB), 20 CPU threads, 62 GB RAM + 1 GB swap. All seeds of a launch train in
parallel on the GPU under NVIDIA MPS.

| Run (seeds running at the same time) | Steps/s per seed | Time for 7.5M |
|---|---|---|
| COPA (3) | 865 | 2.4 h |
| A-QMIX + A-QMIX-full (6) | 512 | 4.1 h |
| DyCon old A + B (6) | 400–415 | 5.0–5.2 h |
| DyCon old + ψ A + B (6, then 5) | 294–300 | 6.9–7.1 h |
| DyCon new A + B (6) | 268–275 | 7.6–7.8 h |
| DyCon new + ψ frozen, A + B (5) | 397–410 | 5.1–5.3 h |
| DyCon old frozen A + 1 B seed (4) | 482–499 | ≈ 4.3 h (projected) |
| DyCon old + ψ B, 1 seed alone (1) | 564 | 3.7 h |

- **Throughput depends on how many runs share the machine.** Running alone is about 1.9× faster per seed than
  running with 5 others, but the total throughput is higher with more seeds.
- **DyCon is slower than A-QMIX at equal load (6 seeds): 1.25× for the old training, 1.9× for the new.** Every
  update re-runs the K consensus rounds over a 5-step window, and the new training adds the plan losses and
  statistics.
- **RAM:** about 10 GB per DyCon seed (trainer 6.9 GB in A, 8.5 GB in B, plus environment and Val workers).
  **At most 5 DyCon seeds fit at once.** With 6, one seed was killed by the kernel (OOM) on 2026-11-23. A DyCon
  replay window is ≈ 20 kB, so the full buffer ($10^5$ windows) is ≈ 2 GB in mode A.
- **Evaluation (S5, 1000 episodes per seed, all seeds in parallel):** 100 s for the baselines, 160–270 s for
  DyCon.
- **Parameters:**

  | | Agent | Mixer | Other |
  |---|---|---|---|
  | DyCon | 443–453k | 998k | posterior 350k |
  | A-QMIX / A-QMIX-full | 383k | 998k | – |
  | COPA | 399k | 132k | coach 250k, VI 283k |

---

### 14. Investigation leads

#### 14.1 More seeds

The seed-to-seed std dominates every comparison. Seeds needed per arm for 80 % power at α = 0.05 (two-sided,
normal approximation):

| Comparison | Std (a, b) | Difference to detect | Seeds per arm |
|---|---|---|---|
| DyCon new vs A-QMIX | 4.3, 15.2 | 11.4 | **16** |
| DyCon new vs old | 4.3, 5.3 | 9.2 | 5 |
| old + ψ vs old | 10.7, 5.3 | 10 | 12 |
| two DyCon variants | 5, 5 | 5 | 16 |

- **Plan:** add seeds 1007 and 1009 to the method of interest first. That brings DyCon new vs old to the 5
  needed.
- **A-QMIX is the expensive arm** (std 15). Its runs are cheap (4 h for 6 seeds), so add A-QMIX seeds in
  parallel.
- **Command:** `bash scripts/dycon_train.sh --tag <TAG> --seeds 1007 1009` (add `--methods aqmix` for the
  baseline).
- **Memory:** stay at 5 seeds at a time.

#### 14.2 Frozen schedules (`--freeze-schedules-at 5000000`)

- **Hypothesis.** With the schedules stretched to 7.5M, the network never trains at its final settings (ε = 0.05,
  $T_r = 0.3$) before the end. Freezing at 5M gives it 2.5M steps there. The run that grows most after 5M (old + ψ,
  +21) should gain most.
- **Status.**
  - New + ψ frozen: Val +5 over new, but confounded and carried by one seed.
  - Old frozen: running.
- **Next.**
  1. Evaluate `tr_A_f5Mpsi` and, when done, `tr_A_old_f5M` on S5.
  2. Run **new frozen without ψ** to separate the two changes.
- **Decision rule:** keep the freeze if it beats the unfrozen run of the same method on S5 by more than the seed
  noise (≈ 10 with 3 seeds). It keeps the same 7.5M budget as the baselines, so no baseline rerun is needed.

#### 14.3 Larger observation area

- **Evidence.** Full observation is the single largest effect measured: A-QMIX-full − A-QMIX = +39 (p = 0.047).
  It works through skill-matched pick-ups and zero unseen breaches (§10.5).
- **Hypothesis.** A larger $\rho_o$ helps every method. For DyCon it can go either way relative to A-QMIX: there
  is less to share, but ψ summarises a richer view.
- **Commands** (same value for every method, which A-QMIX-full ignores):

  ```bash
  bash scripts/dycon_train.sh --tag A_r015 --obs-radius 0.15                  # DyCon, 0.98 m
  bash scripts/dycon_train.sh --tag AQ_r015 --obs-radius 0.15 --methods aqmix  # baseline, same radius
  ```

  In mode B the cone follows `--cone-range <m>`, not `--obs-radius`.
- **Decision rule.** The interesting quantity is the **DyCon − A-QMIX gap as a function of $\rho_o$**. If it
  grows, communication is more valuable with richer local views. If it shrinks, DyCon mainly compensates for
  blindness.

#### 14.4 Isolating the consensus (new, recommended first)

The data cannot yet attribute DyCon's gain (§10.2, §10.4). Three ablations, each cheap (one config flag) and
3–5 seeds:

| Ablation | Command | What it isolates |
|---|---|---|
| **No communication** | `dycon_train.sh --tag A_K0 --K 0` | DyCon's own architecture (carried GRU, losses, reconnection) without any message: compared with A-QMIX it gives the non-communication part; compared with DyCon new, the value of communication |
| **No ψ read** | `dycon_train.sh --tag A_noread --no-q-read-psi` | whether the new training's gain is the ψ read (a plan-free channel) |
| **No plan losses** | `dycon_train.sh --tag A_noplan --lambda-div 0 --lambda-cap 0` | whether $\mathcal L_{div}$ / $\mathcal L_{cap}$ cause the uniform plans |

**Monitor `role_entropy` / `plan_entropy_frac` in every run.** A DyCon whose plan stays at ln 3 is not using the
consensus, whatever its reward.

#### 14.5 Invader information in ψ

- **Mode A:** one seed in three learned a clearly better defending strategy (§12.3).
- **Mode B:** no gain, because the bottleneck there is catching, not knowing (§9.3).
- **Next.**
  - Combine with the frozen schedule and more seeds, to measure how often the defending strategy appears.
  - In mode B, address the stale position, e.g. by predicting the invader's position $d_p$ steps ahead from its
    known straight path to home. This is not implemented.

---

### 15. Twelve-seed results and the validity of the claims (2026-12-07)

**Protocol:** S5 test set (5 agents, 1 invader), 1000 fixed scenarios per seed, greedy policy, best-on-Val checkpoint per seed; mean ± std over the seed means; Welch's t-test against `+v4A_std`.

**Runs:** the `+` runs (`chain_seeds12.sh`) each have 12 seeds: the original seeds were copied (same code; the DyCon4 learner is not bitwise deterministic on the GPU, the stock code is), and the new seeds are 1011–1023. The 2 seeds farthest from the median were then removed per run (`dycon4/outliers.py`, rule fixed before training).

**All 12 seeds (main result):**

| Rank | Run | What | Reward | vs `+v4A_std` |
|---|---|---|---|---|
| 1 | `+COPA_std` | COPA (omniscient coach) | 164.9 ± 14.6 | +30.8 (p < 0.001) |
| 2 | `+v4A_obs02` | v4, radius 0.2 L | 154.8 ± 3.2 | +20.7 (p < 0.001) |
| 3 | `+v4A_std` | v4, radius 0.1 L | 134.1 ± 14.7 | — |
| 4 | `+v4A_noCons` | v4 without consensus (ε = 0) | 130.0 ± 11.2 | −4.1 (p = 0.45) |
| 5 | `+AQMIX_memComm` | A-QMIX + memory + map + radio | 125.3 ± 6.7 | −8.8 (p = 0.079) |
| 6 | `+AQMIX_std` | A-QMIX | 113.0 ± 13.0 | −21.1 (p = 0.001) |

**2 outliers removed (sensitivity check):**

| Rank | Run | Reward | vs `+v4A_std` |
|---|---|---|---|
| 1 | `+COPA_std` | 169.4 ± 10.7 | +31.1 (p < 0.001) |
| 2 | `+v4A_obs02` | 155.7 ± 2.6 | +17.5 (p = 0.001) |
| 3 | `+v4A_std` | 138.3 ± 12.0 | — |
| 4 | `+AQMIX_memComm` | 127.5 ± 4.7 | −10.8 (p = 0.022) |
| 5 | `+v4A_noCons` | 126.2 ± 7.6 | −12.1 (p = 0.017) |
| 6 | `+AQMIX_std` | 108.3 ± 7.0 | −30.0 (p < 0.001) |

**Validity of the claims:**

| Claim | Verdict |
|---|---|
| A wider view (0.2 L) helps v4 (and makes training consistent: ± 3 against ± 15) | **solid** |
| v4 beats A-QMIX | **solid** |
| COPA beats v4 | **solid** (COPA's coach sees the whole state) |
| v4's plan layer beats the same information without it | **borderline**: significant only after the trimming |
| Consensus itself helps | **not established**: the trimming removed v4's two worst seeds and the no-consensus run's two best; on all seeds the difference is −4.1 (p = 0.45) |

**Reading:** perception is the main lever; consensus adds a small, unproven gain on reward, and a small gain on defence (caught 4.6 against 4.2, breaches 1.5 against 1.8). The 3–5-seed ablations of §12 and §14 remain hints.

**Running (`dycon4/scripts/chain_v4abl.sh`, started 2026-12-07):**
- `+v4B_std`: 12-seed mode B + ego;
- deployment-memory ablation: GRU reset every 73 and every 37 steps (60 s = 600 steps > 100; the map is not reset);
- consensus timing: K = 3 rounds every 4 steps, or only when someone observes something new;
- 6 seeds each for the ablations, 1 outlier removed. Tables: `results_v4/v4abl_compare_S5.txt`.

### 16. DyCon v5: no task-specific job rules (implemented 2026-12-07, trained 2026-12-10)

#### 16.1 How v5 differs from v4

v4's job layer is hand-coded for this task. v5 (`dycon5/`) replaces **exactly** that layer and keeps everything else:
- the encoder;
- the rule-based map and ψ (46);
- the consensus (warm start α = 0.7, K = 3 rounds of attention averaging);
- the GRU, and the Q-head on `[h; z; τ]`;
- `L_job`, job exploration, and the timing and memory switches.

| Piece | v4 | v5 entity-based (EB) | v5 fully latent (FL) |
|---|---|---|---|
| Job set (plan columns) | 5 named jobs: harvest R / G / B, intercept, scout | m = 8: "serve map slot k" (home included) | m = 5 unnamed jobs |
| Availability $a_{ijt}$ | per-job rules (a present resource of colour t, invader known, ...) | slot k known and present in i's map | always 1 |
| Proposal features $f_{ijt}$ | 12 hand-built per job | 15 generic: $\lVert p_j-x_k\rVert$, age, present, slot one-hot (8), j's held item (4) | job one-hot (m), j's held item (4), j's position (2) |
| Decoding job → target | `decode_targets`: **greedy nearest-pair matching** among the agents agreed on the same harvest colour; intercept = invader 1 step ahead; scout = evenly spaced ring points | target = the chosen slot's position $x_k$ in i's map | pointer $s_{itk} = W_q[e_i; \mathrm{emb}_t]\cdot W_k[\text{entry}_k]/\sqrt d$, hard argmax (straight-through in training) |
| Coupling of the agents' targets | yes (matching on the agreed plan copy) | none | none |

Unchanged in all three:
- the plan $P_i[j]=\mathrm{softmax}\big((L_i[j]-\infty(1-a_{ij}))/T_r\big)$ with $z_i=P_i[i]$;
- the target features $\tau_i=[x^\star-p_i,\ \lVert x^\star-p_i\rVert,\ \text{known},\ \text{age}/10]$;
- $Q_i(a)=\mathrm{MLP}([h_i;z_i;\tau_i])$;
- the loss $L=L_{TD}+0.01L_{acc}+0.001L_{MI}+0.01L_{coh}+0.1L_{job}$ ($+0.01L_{target}$, diagnostic), with
  $L_{job}=\mathrm{CE}\big(P_i[i],\ \mathrm{softmax}_t\max_a Q_i([h;z;\tau_t])\big)$.

#### 16.2 Results (S5, best_val; Welch against `+v4A_std`)

| Run | Seeds | All seeds | Outliers removed | vs v4 (all seeds) |
|---|---|---|---|---|
| `+v5A_fl` (FL) | 12 | 140.2 ± 15.4 | 145.1 ± 11.1 | +6.1 (p = 0.33) |
| `tr_A_v5_eb` (EB) | 6 | 135.1 ± 10.3 | 137.9 | +1.0 (p = 0.87) |
| `+v4A_std` (v4) | 12 | 134.1 ± 14.7 | 138.3 ± 12.0 | — |

v5 matches v4 without the task-specific job layer. No difference is significant; with 6 against 12 seeds only gaps of about 17 points are detectable at 80 % power.

#### 16.3 Plan knockouts at test time (`r_evals/plan_knockout_20261210/`; paired over the same 6 checkpoints)

| Knockout | v5 FL | v4 |
|---|---|---|
| τ = 0 | −3.6 (p = 0.03) | −4.9 (p = 0.03) |
| z uniform | −2.5 (p = 0.02) | −0.1 (p = 0.70) |
| both | −6.5 (p = 0.004) | −5.2 (p = 0.04) |

The trained policies keep about 95 % of their reward without the plan channel, so most of the reward sits in the encoder + GRU core.

#### 16.4 Homogeneous targets (open problem 3; `r_evals/plan_homogeneity_20261210/`)

Greedy replays, first 10 S5 scenarios, every seed. Pairs of **non-carrying** agents heading to the same target:
- v4 0.18 and `obs02` 0.17;
- **v5 FL 0.62 and v5 EB 0.53** (Welch on per-seed fractions: p < 1e-4).

Job labels are shared about equally often in all four runs (0.47–0.53 of pairs). v4's complementarity therefore comes from the hand-coded matching in `decode_targets`, not from the consensus.

**The problem is kept open on purpose (user, 2026-12-11):** it shows that an explicit job allocation (as in v4) is needed. A learned assignment decoder was proposed and rejected as too close to UMBRA.

### 17. Is the plan needed as an input? `tr_A_v4_noplanQ` (2026-12-10)

**The arm** (`dycon4/agent_noplan.py`, `v4.plan_to_q: false`):
- $Q=\mathrm{MLP}(h)$ and GRU input $[e;a_{prev}]$;
- the own map enters the encoder as 8 tokens;
- $c$ is in the encoder and $L_{job}$ is off;
- the plan is still computed and trained by $L_{acc}, L_{MI}, L_{coh}$.

The plan collapsed to "scout" within 0.4M steps (entropy 0.007).

| Run | Seeds | All seeds | Outliers removed | Delivered |
|---|---|---|---|---|
| `+v4A_std` | 12 | 134.1 | 138.3 | 18.6 |
| `+AQMIX_memComm` | 12 | 125.3 | 127.5 | 15.4 |
| `tr_A_v4_noplanQ` | 6 | 114.7 ± 21.4 | 122.5 | 14.1 |
| `+AQMIX_std` | 12 | 113.0 | 108.3 | 14.5 |

- **Against v4:** −19.4 (p = 0.08) on all seeds, −15.7 (p = 0.03) with outliers removed, −28.6 (p = 0.02) on the same 6 seeds.
- **Reading:** without a working plan v4 falls to the level of the A-QMIX memory baselines; the loss is in deliveries. Knocking the plan out of a *trained* v4 costs only about 5 %, so the plan matters mainly **during training**.
- **Open (problem 1):** this arm cannot tell whether the gain comes from the agents *seeing* the targets while they learn, or from the training signal (`L_job`). Its plan collapsed.

### 18. Problem 1 arm: auxiliary plan-aware critic `tr_A_v4_auxQ` (2026-12-11, training)

`dycon4/agent_auxq.py`, `v4.aux_q: true`. The agent **acts exactly like noplanQ**, and adds two things:
- $q^{aux}_i=\mathrm{MLP}([h_i;z_i;\tau_i])$ (v4's Q-head), trained by TD through its **own** COPA mixer $\big(\mathrm{Mix}^{aux}(q^{aux}_{1..n}[a])$ against $r+\gamma\,\mathrm{Mix}^{aux\prime}(\max_a q^{aux\prime})\big)$, and never used for acting;
- v4's $L_{job}$ computed on $q^{aux}$ (λ = 0.1).

$L = L_{TD}+L^{aux}_{TD}+0.1L_{job}+$ v4's plan losses. The auxiliary gradient reaches the shared encoder and GRU.

**Reading the result:**
- auxQ ≈ v4: the training signal alone restores the gain;
- auxQ ≈ noplanQ (114.7): the agents must see the targets as input while they learn.

6 seeds, `dycon4/scripts/chain_auxq.sh` → `results_v4/auxq_compare_S5.txt`.

### 19. DyCon_Mag1: MAGNET implemented (`dycon_mag1/`, 2026-12-11)

**Design:** `docs/MAGNET_IMPLEMENTATION.md`. This is the main arm only; the M0 scripted gate and the ablation arms are deferred. The package is a patch layer over `dycon5` (v5 EB claim matrix); no other package is edited. Per step and agent $i$:

1. **Importance copies:** $u_i[e]$ is carried. The proposal is $f_u(\phi_{ie})=1+\tanh(\mathrm{MLP})$, the warm start $0.7u_{prev}+0.3f_u$, and per round
   $u\leftarrow(1-\varepsilon)u+\varepsilon\sum_l w_{il,e}u_l[e]+\varepsilon_{loc}[e\in\text{view}](f_u-u)$,
   over the senders that hold $e$, with the round's attention weights. $u$ travels in ψ ($d_\psi$ = 46 + 8 = 54).
2. **Field:** $\Phi_i(x)=\sum_e(\text{claim}_{ie}-a_{ie})\,\kappa(\lVert x-p_e\rVert)$, with:
   - $\kappa(d)=\tfrac12[(1+(d/0.05)^2)^{-1/2}+(1+(d/0.3)^2)^{-1/2}]$;
   - $a_{ie}=(\text{prior}_{ie}+15\tanh f_A)\,u_{ie}$, where the prior is $10\,\text{skill}+1$ for a resource with free hands, 1 for home when carrying, and 4 for the invader;
   - $\text{claim}_{ie}=\eta\sum_{j\neq i}\varrho_{ij}P_i[j,e]$ and $\varrho_{ij}=\sigma(f_\varrho(c_i,c_j,p_j-p_i,\text{age}))$.
3. **Own claim row from the field**, after every round: $L_i[i,e]=-\Phi_i(p_e)/\tau_f$.
4. **Readout:** $Q_i(a)=-\beta[\Phi_i(\tilde p(a))-\Phi_i(\tilde p(0))]+\rho([h;\Delta\Phi;c;\text{hold};t_{breach}])_a$, with the look-ahead $\tilde p=p+vt+\tfrac12a_{max}t^2u_a$ ($t$ = 1 step, $a_{max}=5\cdot$speed). Q reads no message.
5. **Losses:** $L=L_{TD}+0.01L_{acc}+0.01L_{res}+0.1L_{int}$. $L_{int}$ is the CE of the own row against the slot reached 12 steps later; replay windows are pushed 8 steps late to label them.

**Deviations from the design:**
- the intent horizon is 12 steps (the delay must be a multiple of the window);
- `L_job` is off and job exploration is off;
- the consensus-timing switches are refused.

**Tests:** 11 tests pass (`dycon_mag1/tests`): the kernel and an isolated well, the descent direction, gradcheck, the skip prior, the factory and flags-off identity (v5 unchanged), the own row, importance with ε = 0, Q depending on teammates only through Φ, gradients reaching every part, message bytes, speed, delayed-window labels, and a CPU smoke training.

### 20. DyCon_Umbra1: UMBRA-lite V0 implemented (2026-12-11) — FAILED BADLY, code and results deleted

**Status: failed badly.** S5 23.5 ± 10.3 against v4's 134.1 (6 seeds, p < 0.0001); validation peaked at 8–28 around 0.2–0.6 M steps, then fell to between −10 and 0 by 7.5 M. Aborted (user, 2026-12-15); `dycon_umbra1/` and `results_umbra1/` deleted (user, 2026-12-16). The code is still in git history (commit `87f2a4b`). The full execution record and the numbers are in `docs/UMBRA_IMPLEMENTATION.md` §17.

**Design:** `docs/UMBRA_IMPLEMENTATION.md`. This is variant V0 only; the U0 gate and V1–V5 are deferred. Agents agree on a **price per contested entity** (6 resources + invader) instead of an assignment.

- **Candidates** (12): home (if carrying), the 6 resources (known, present, free hands), the invader's earliest reachable **intercept point** before the breach, and 4 scout anchors on the ring r = 0.7.
- **Prices:**
  - the Price-Student gives $\lambda_i^{(0)}(k)=\mathrm{softplus}(S([\phi_{ik};e_i]))$;
  - K = 3 radio rounds average each slot's price over $i$ and the heard senders holding it, with **equal weights** (the senders' degrees are not in the message, so the design's Metropolis–Hastings weights are replaced);
  - prices travel in ψ ($d_\psi$ = 54); the message carries no plan rows.
- **Utility:** $\tilde u_i(e)=Q_i(e)-\lambda_i(e)$, where $Q_i(e)=\langle W_q[h;c],W_kf(\phi_{ie})\rangle/\sqrt{d}+b(\phi_{ie})$ is an entity pointer over 16 features per candidate.
- **Acting:**
  1. ε-greedy over valid targets;
  2. a **one-round claim protocol** on the last round's links (the higher $\tilde u$ keeps a contested target; the loser takes its best target that no heard claimant holds);
  3. a scripted **navigator** (velocity matching at $v_\infty$ = speed) turns the target into one of the 5 forces.
- **Training:**
  - a hindsight **assignment LP** on the true state of every window start (scipy HiGHS) gives item prices $p^\star$ (duals);
  - the **Price-Teacher** (attention over the global state) is fitted with $L_{dual}=\lVert\lambda_s-p^\star\rVert^2$ and distilled into the student, $L_{distill}=\sum c_i(e)(\lambda_i-\mathrm{sg}\,\lambda_s)^2$;
  - the online unroll uses teacher prices with probability $1-\alpha$, with α going 0 → 1 over the first half of training;
  - the **unchanged COPA mixer** mixes $\tilde u$;
  - the TD target is the target network's $\tilde u$ of the **post-claim** greedy choice (the claim protocol is replayed).
- **Other deviations:** the reconnection rule is off (it steers primitive actions), and the claim round reuses the last consensus round's links instead of an extra (K+1)-th round.
- **Theorem 2, numerical check:** with ε = 0.3 price noise, 7 of 60 synthetic instances end below $W^\star-2\varepsilon\min(N,J)$ with the one-round protocol. This is recorded in `docs/UMBRA_IMPLEMENTATION.md` §17.1; the protocol was not changed.
- **Tests:** 10 tests pass: LP against brute force plus complementary slackness, Theorem 2, the claim protocol, the navigator (including the MPE physics), intercept, the factory and flags-off identity, price-consensus contraction, the teacher never called when acting, the monotone mixer (IGM), message bytes, and smoke training plus evaluation.

### 21. Open problems (2026-12-11, updated 2026-12-15)

| # | Problem | Status |
|---|---|---|
| 1 | Does the plan help training through *seeing the targets* or through *`L_job`*? | **answered (2026-12-12): through seeing the targets.** `tr_A_v4_auxQ` (plan seen only by an auxiliary critic trained with `L_job`) scores 117.4 ± 3.7 (6 seeds), the same as `tr_A_v4_noplanQ` (114.7, p = 0.77) and 16.6 below v4 (p = 0.003): `L_job` alone does not recover v4 |
| 3 | v5 targets are homogeneous (53–62 % same-target pairs, against 18 % in v4) | **kept open on purpose**: evidence that explicit job allocation is needed. v4.2 latent (latent jobs, `dycon42/`) **failed** the gate (0.47 > 0.25 after 3 seeds; S5 132.9). v4.2 (explicit jobs) scores best but shares resource targets more than v4 (0.29 against 0.17, §23.4) |
| — | K sweep of the consensus schedule | open |
| — | **v4.2: the v4 ablations repeated** (user, 2026-12-15): 15 tests, §23.7 | 12 seeds and radius 0.2 done; consensus batch and coefficient arms in the 2026-12-17 campaign |
| — | v4.2: why free agents share resource targets more than in v4 (§23.4) | open |
| — | Magnet2 (`dycon_mag2/`): the learned field collapses flat in the first 100k steps and the agents idle (S5 15.2); `r_evals/mag2_field_20261214/diag/` | **standby / work in progress** (user, 2026-12-15); one diagnostic run (intent loss off) is queued |
| — | DyCon_Umbra1 (S5 23.5) | **failed badly, aborted** (user, 2026-12-15); code and results deleted 2026-12-16; record in `docs/UMBRA_IMPLEMENTATION.md` §17 |
| — | Multi-invader map, mode B with several invaders | postponed |
| — | **Agents are penetrable in training** (user, 2026-12-12: make them non-penetrable). The MPE contact is soft (`copa/multiagent-particle-envs/multiagent/core.py: get_collision_force`, `contact_force` 1e2, `contact_margin` 1e-3): a penalty force, so agents can overlap | open |

### 22. Campaign 2026-12-11: auxQ, Mag1, Umbra1 (results)

*Filled in automatically by `scripts/chain_final.sh` from the chain tables (S5, best_val; Welch). Folder: `r_evals/final_compare_20261213`.*

#### auxQ (problem 1)

```
### tr_A_v4_auxQ - outliers removed (+ runs: 2 of 12; 6-seed arms: 1) - tier list, Welch vs +v4A_std
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +v4A_std                  10     138.3 +/- 12.0        4.7 +/- 0.8        1.5 +/- 0.5       21.0 +/- 2.0       19.1 +/- 1.9
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2
                                   EXCLUDED seed 1013 (114.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 114.7)
                                   EXCLUDED seed 1023 (111.5): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 111.5)
   2 +AQMIX_memComm            10      127.5 +/- 4.7        4.3 +/- 0.2        1.8 +/- 0.1       17.4 +/- 0.8       15.8 +/- 0.7   -10.8 (p = 0.022)
                                   per seed: 1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
                                   EXCLUDED seed 1001 (113.1): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 113.1)
                                   EXCLUDED seed 1013 (115.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 115.7)
   3 +v4A_noCons               10      126.2 +/- 7.6        4.1 +/- 0.1        1.9 +/- 0.1       19.0 +/- 1.2       17.2 +/- 1.0   -12.1 (p = 0.017)
                                   per seed: 1001: 128.0  1003: 118.8  1005: 120.4  1009: 124.8  1011: 137.6  1015: 125.9  1017: 119.7  1019: 141.0  1021: 124.9  1023: 120.8
                                   EXCLUDED seed 1007 (151.3): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 125.4, reward 151.3)
                                   EXCLUDED seed 1013 (146.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 125.4, reward 146.7)
   4 tr_AQ_mem                  5     122.9 +/- 22.5        4.2 +/- 0.5        1.8 +/- 0.3       16.3 +/- 2.3       14.7 +/- 2.1   -15.3 (p = 0.211)
                                   per seed: 1001: 104.8  1003: 160.9  1005: 107.5  1007: 122.2  1009: 119.3
   5 tr_A_v4_noplanQ            5     122.5 +/- 10.5        4.1 +/- 0.5        2.0 +/- 0.3       16.6 +/- 0.7       15.0 +/- 0.7   -15.7 (p = 0.028)
                                   per seed: 1001: 121.2  1003: 138.9  1005: 110.9  1007: 124.3  1009: 117.2
                                   EXCLUDED seed 1011 (75.3): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 119.2, reward 75.3)
   6 tr_A_v4_auxQ               5      118.6 +/- 2.5        3.7 +/- 0.1        2.2 +/- 0.1       16.6 +/- 0.9       14.9 +/- 0.8   -19.6 (p = 0.001)
                                   per seed: 1001: 122.3  1005: 117.6  1007: 117.1  1009: 120.0  1011: 116.1
                                   EXCLUDED seed 1003 (111.5): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 117.3, reward 111.5)
   7 +AQMIX_std                10      108.3 +/- 7.0        3.9 +/- 0.2        2.1 +/- 0.2       15.7 +/- 1.0       14.1 +/- 1.0   -30.0 (p = 0.000)
                                   per seed: 1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1021: 113.4  1023: 104.6
                                   EXCLUDED seed 1001 (129.4): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 129.4)
                                   EXCLUDED seed 1019 (143.2): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 143.2)

### All seeds (no removal)
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   2 +v4A_noCons               12     130.0 +/- 11.2        4.2 +/- 0.4        1.8 +/- 0.3       19.6 +/- 1.8       17.8 +/- 1.6   -4.1 (p = 0.453)
                                   per seed: 1001: 128.0  1003: 118.8  1005: 120.4  1007: 151.3  1009: 124.8  1011: 137.6  1013: 146.7  1015: 125.9  1017: 119.7  1019: 141.0  1021: 124.9  1023: 120.8
   3 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -8.8 (p = 0.079)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   4 tr_AQ_mem                  5     122.9 +/- 22.5        4.2 +/- 0.5        1.8 +/- 0.3       16.3 +/- 2.3       14.7 +/- 2.1   -11.1 (p = 0.350)
                                   per seed: 1001: 104.8  1003: 160.9  1005: 107.5  1007: 122.2  1009: 119.3
   5 tr_A_v4_auxQ               6      117.4 +/- 3.7        3.8 +/- 0.1        2.2 +/- 0.1       16.5 +/- 0.8       14.8 +/- 0.8   -16.6 (p = 0.003)
                                   per seed: 1001: 122.3  1003: 111.5  1005: 117.6  1007: 117.1  1009: 120.0  1011: 116.1
   6 tr_A_v4_noplanQ            6     114.7 +/- 21.4        3.9 +/- 0.6        2.0 +/- 0.4       15.5 +/- 2.7       14.1 +/- 2.4   -19.4 (p = 0.083)
                                   per seed: 1001: 121.2  1003: 138.9  1005: 110.9  1007: 124.3  1009: 117.2  1011: 75.3
   7 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -21.1 (p = 0.001)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6

### Same 6 seeds (1001 1003 1005 1007 1009 1011), all seeds kept
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +v4A_std                   6     143.2 +/- 10.3        4.9 +/- 0.7        1.3 +/- 0.5       21.7 +/- 1.6       19.8 +/- 1.4
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6
   2 +v4A_noCons                6     130.1 +/- 12.3        4.2 +/- 0.2        1.8 +/- 0.2       19.6 +/- 2.1       17.7 +/- 1.8   -13.1 (p = 0.075)
                                   per seed: 1001: 128.0  1003: 118.8  1005: 120.4  1007: 151.3  1009: 124.8  1011: 137.6
   3 +AQMIX_memComm             6      124.0 +/- 7.2        4.2 +/- 0.1        1.8 +/- 0.1       16.8 +/- 1.4       15.2 +/- 1.3   -19.2 (p = 0.005)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9
   4 tr_AQ_mem                  5     122.9 +/- 22.5        4.2 +/- 0.5        1.8 +/- 0.3       16.3 +/- 2.3       14.7 +/- 2.1   -20.3 (p = 0.117)
                                   per seed: 1001: 104.8  1003: 160.9  1005: 107.5  1007: 122.2  1009: 119.3
   5 tr_A_v4_auxQ               6      117.4 +/- 3.7        3.8 +/- 0.1        2.2 +/- 0.1       16.5 +/- 0.8       14.8 +/- 0.8   -25.8 (p = 0.001)
                                   per seed: 1001: 122.3  1003: 111.5  1005: 117.6  1007: 117.1  1009: 120.0  1011: 116.1
   6 tr_A_v4_noplanQ            6     114.7 +/- 21.4        3.9 +/- 0.6        2.0 +/- 0.4       15.5 +/- 2.7       14.1 +/- 2.4   -28.6 (p = 0.021)
                                   per seed: 1001: 121.2  1003: 138.9  1005: 110.9  1007: 124.3  1009: 117.2  1011: 75.3
   7 +AQMIX_std                 6     109.2 +/- 12.0        4.0 +/- 0.3        2.0 +/- 0.2       15.6 +/- 1.3       14.0 +/- 1.3   -34.0 (p = 0.000)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8

### All seeds, Welch vs tr_A_v4_noplanQ
rank run                    seeds             reward             caught           breaches          collected          delivered   vs tr_A_v4_noplanQ
-----------------------------------------------------------------------------------------------------------------------------------------------------
   1 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1   +19.4 (p = 0.083)
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   2 +v4A_noCons               12     130.0 +/- 11.2        4.2 +/- 0.4        1.8 +/- 0.3       19.6 +/- 1.8       17.8 +/- 1.6   +15.3 (p = 0.148)
                                   per seed: 1001: 128.0  1003: 118.8  1005: 120.4  1007: 151.3  1009: 124.8  1011: 137.6  1013: 146.7  1015: 125.9  1017: 119.7  1019: 141.0  1021: 124.9  1023: 120.8
   3 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   +10.7 (p = 0.283)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   4 tr_AQ_mem                  5     122.9 +/- 22.5        4.2 +/- 0.5        1.8 +/- 0.3       16.3 +/- 2.3       14.7 +/- 2.1   +8.3 (p = 0.551)
                                   per seed: 1001: 104.8  1003: 160.9  1005: 107.5  1007: 122.2  1009: 119.3
   5 tr_A_v4_auxQ               6      117.4 +/- 3.7        3.8 +/- 0.1        2.2 +/- 0.1       16.5 +/- 0.8       14.8 +/- 0.8   +2.8 (p = 0.767)
                                   per seed: 1001: 122.3  1003: 111.5  1005: 117.6  1007: 117.1  1009: 120.0  1011: 116.1
   6 tr_A_v4_noplanQ            6     114.7 +/- 21.4        3.9 +/- 0.6        2.0 +/- 0.4       15.5 +/- 2.7       14.1 +/- 2.4
                                   per seed: 1001: 121.2  1003: 138.9  1005: 110.9  1007: 124.3  1009: 117.2  1011: 75.3
   7 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -1.7 (p = 0.865)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6

### All seeds, Welch vs +AQMIX_memComm
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +AQMIX_memComm
----------------------------------------------------------------------------------------------------------------------------------------------------
   1 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1   +8.8 (p = 0.079)
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   2 +v4A_noCons               12     130.0 +/- 11.2        4.2 +/- 0.4        1.8 +/- 0.3       19.6 +/- 1.8       17.8 +/- 1.6   +4.7 (p = 0.231)
                                   per seed: 1001: 128.0  1003: 118.8  1005: 120.4  1007: 151.3  1009: 124.8  1011: 137.6  1013: 146.7  1015: 125.9  1017: 119.7  1019: 141.0  1021: 124.9  1023: 120.8
   3 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   4 tr_AQ_mem                  5     122.9 +/- 22.5        4.2 +/- 0.5        1.8 +/- 0.3       16.3 +/- 2.3       14.7 +/- 2.1   -2.4 (p = 0.827)
                                   per seed: 1001: 104.8  1003: 160.9  1005: 107.5  1007: 122.2  1009: 119.3
   5 tr_A_v4_auxQ               6      117.4 +/- 3.7        3.8 +/- 0.1        2.2 +/- 0.1       16.5 +/- 0.8       14.8 +/- 0.8   -7.9 (p = 0.005)
                                   per seed: 1001: 122.3  1003: 111.5  1005: 117.6  1007: 117.1  1009: 120.0  1011: 116.1
   6 tr_A_v4_noplanQ            6     114.7 +/- 21.4        3.9 +/- 0.6        2.0 +/- 0.4       15.5 +/- 2.7       14.1 +/- 2.4   -10.7 (p = 0.283)
                                   per seed: 1001: 121.2  1003: 138.9  1005: 110.9  1007: 124.3  1009: 117.2  1011: 75.3
   7 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -12.3 (p = 0.010)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6
```

#### DyCon_Mag1

```
### tr_A_mag1 - outliers removed (+ runs: 2 of 12; 6-seed arms: 1) - tier list, Welch vs +v4A_std
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +v5A_fl                   10     145.1 +/- 11.1        5.1 +/- 0.8        1.2 +/- 0.5       22.1 +/- 1.1       20.0 +/- 1.0   +6.8 (p = 0.205)
                                   per seed: 1001: 145.3  1003: 162.9  1007: 133.1  1009: 157.9  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
                                   EXCLUDED seed 1005 (121.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 144.2, reward 121.7)
                                   EXCLUDED seed 1011 (109.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 144.2, reward 109.7)
   2 tr_A_mag1                  5      141.8 +/- 8.9        4.2 +/- 0.2        1.9 +/- 0.1       19.8 +/- 1.5       17.8 +/- 1.4   +3.5 (p = 0.536)
                                   per seed: 1001: 136.0  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
                                   EXCLUDED seed 1003 (163.1): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 140.1, reward 163.1)
   3 +v4A_std                  10     138.3 +/- 12.0        4.7 +/- 0.8        1.5 +/- 0.5       21.0 +/- 2.0       19.1 +/- 1.9
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2
                                   EXCLUDED seed 1013 (114.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 114.7)
                                   EXCLUDED seed 1023 (111.5): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 111.5)
   4 tr_A_v5_eb                 5      137.9 +/- 8.4        4.5 +/- 0.5        1.6 +/- 0.3       21.4 +/- 1.0       19.4 +/- 0.8   -0.3 (p = 0.953)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4
                                   EXCLUDED seed 1011 (120.8): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 136.0, reward 120.8)
   5 +AQMIX_memComm            10      127.5 +/- 4.7        4.3 +/- 0.2        1.8 +/- 0.1       17.4 +/- 0.8       15.8 +/- 0.7   -10.8 (p = 0.022)
                                   per seed: 1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
                                   EXCLUDED seed 1001 (113.1): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 113.1)
                                   EXCLUDED seed 1013 (115.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 115.7)
   6 +AQMIX_std                10      108.3 +/- 7.0        3.9 +/- 0.2        2.1 +/- 0.2       15.7 +/- 1.0       14.1 +/- 1.0   -30.0 (p = 0.000)
                                   per seed: 1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1021: 113.4  1023: 104.6
                                   EXCLUDED seed 1001 (129.4): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 129.4)
                                   EXCLUDED seed 1019 (143.2): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 143.2)

### All seeds (no removal)
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +11.3 (p = 0.103)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v5A_fl                   12     140.2 +/- 15.4        4.9 +/- 0.9        1.4 +/- 0.6       21.4 +/- 1.8       19.5 +/- 1.6   +6.1 (p = 0.332)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
   3 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2   +1.0 (p = 0.867)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   4 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   5 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -8.8 (p = 0.079)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   6 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -21.1 (p = 0.001)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6

### Same 6 seeds (1001 1003 1005 1007 1009 1011), all seeds kept
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +2.1 (p = 0.748)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v4A_std                   6     143.2 +/- 10.3        4.9 +/- 0.7        1.3 +/- 0.5       21.7 +/- 1.6       19.8 +/- 1.4
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6
   3 +v5A_fl                    6     138.4 +/- 20.8        4.8 +/- 1.0        1.4 +/- 0.7       21.3 +/- 2.5       19.3 +/- 2.3   -4.8 (p = 0.628)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7
   4 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2   -8.1 (p = 0.201)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   5 +AQMIX_memComm             6      124.0 +/- 7.2        4.2 +/- 0.1        1.8 +/- 0.1       16.8 +/- 1.4       15.2 +/- 1.3   -19.2 (p = 0.005)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9
   6 +AQMIX_std                 6     109.2 +/- 12.0        4.0 +/- 0.3        2.0 +/- 0.2       15.6 +/- 1.3       14.0 +/- 1.3   -34.0 (p = 0.000)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8

### All seeds, Welch vs tr_A_v5_eb
rank run                    seeds             reward             caught           breaches          collected          delivered   vs tr_A_v5_eb
------------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +10.3 (p = 0.140)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v5A_fl                   12     140.2 +/- 15.4        4.9 +/- 0.9        1.4 +/- 0.6       21.4 +/- 1.8       19.5 +/- 1.6   +5.1 (p = 0.419)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
   3 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   4 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1   -1.0 (p = 0.867)
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   5 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -9.8 (p = 0.071)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   6 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -22.1 (p = 0.002)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6
```

#### DyCon_Umbra1

```
### tr_A_umbra1 - outliers removed (+ runs: 2 of 12; 6-seed arms: 1) - tier list, Welch vs +v4A_std
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 +v5A_fl                   10     145.1 +/- 11.1        5.1 +/- 0.8        1.2 +/- 0.5       22.1 +/- 1.1       20.0 +/- 1.0   +6.8 (p = 0.205)
                                   per seed: 1001: 145.3  1003: 162.9  1007: 133.1  1009: 157.9  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
                                   EXCLUDED seed 1005 (121.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 144.2, reward 121.7)
                                   EXCLUDED seed 1011 (109.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 144.2, reward 109.7)
   2 tr_A_mag1                  5      141.8 +/- 8.9        4.2 +/- 0.2        1.9 +/- 0.1       19.8 +/- 1.5       17.8 +/- 1.4   +3.5 (p = 0.536)
                                   per seed: 1001: 136.0  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
                                   EXCLUDED seed 1003 (163.1): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 140.1, reward 163.1)
   3 +v4A_std                  10     138.3 +/- 12.0        4.7 +/- 0.8        1.5 +/- 0.5       21.0 +/- 2.0       19.1 +/- 1.9
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2
                                   EXCLUDED seed 1013 (114.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 114.7)
                                   EXCLUDED seed 1023 (111.5): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 136.7, reward 111.5)
   4 tr_A_v5_eb                 5      137.9 +/- 8.4        4.5 +/- 0.5        1.6 +/- 0.3       21.4 +/- 1.0       19.4 +/- 0.8   -0.3 (p = 0.953)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4
                                   EXCLUDED seed 1011 (120.8): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 136.0, reward 120.8)
   5 +AQMIX_memComm            10      127.5 +/- 4.7        4.3 +/- 0.2        1.8 +/- 0.1       17.4 +/- 0.8       15.8 +/- 0.7   -10.8 (p = 0.022)
                                   per seed: 1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
                                   EXCLUDED seed 1001 (113.1): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 113.1)
                                   EXCLUDED seed 1013 (115.7): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 127.0, reward 115.7)
   6 +AQMIX_std                10      108.3 +/- 7.0        3.9 +/- 0.2        2.1 +/- 0.2       15.7 +/- 1.0       14.1 +/- 1.0   -30.0 (p = 0.000)
                                   per seed: 1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1021: 113.4  1023: 104.6
                                   EXCLUDED seed 1001 (129.4): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 129.4)
                                   EXCLUDED seed 1019 (143.2): auto rule (user 2026-12-02): 2 farthest from the median of 12 seeds (median 109.9, reward 143.2)
   7 tr_A_umbra1                5       20.4 +/- 7.7        2.1 +/- 0.2        3.3 +/- 0.2        4.1 +/- 1.4        3.4 +/- 1.1   -117.8 (p = 0.000)
                                   per seed: 1001: 20.7  1003: 31.1  1005: 11.4  1009: 15.1  1011: 23.9
                                   EXCLUDED seed 1007 (39.1): auto rule (user 2026-12-02): 1 farthest from the median of 6 seeds (median 22.3, reward 39.1)

### All seeds (no removal)
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +11.3 (p = 0.103)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v5A_fl                   12     140.2 +/- 15.4        4.9 +/- 0.9        1.4 +/- 0.6       21.4 +/- 1.8       19.5 +/- 1.6   +6.1 (p = 0.332)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
   3 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2   +1.0 (p = 0.867)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   4 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   5 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -8.8 (p = 0.079)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   6 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -21.1 (p = 0.001)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6
   7 tr_A_umbra1                6      23.5 +/- 10.3        2.2 +/- 0.2        3.3 +/- 0.2        4.4 +/- 1.5        3.7 +/- 1.3   -110.5 (p = 0.000)
                                   per seed: 1001: 20.7  1003: 31.1  1005: 11.4  1007: 39.1  1009: 15.1  1011: 23.9

### Same 6 seeds (1001 1003 1005 1007 1009 1011), all seeds kept
rank run                    seeds             reward             caught           breaches          collected          delivered   vs +v4A_std
----------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +2.1 (p = 0.748)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v4A_std                   6     143.2 +/- 10.3        4.9 +/- 0.7        1.3 +/- 0.5       21.7 +/- 1.6       19.8 +/- 1.4
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6
   3 +v5A_fl                    6     138.4 +/- 20.8        4.8 +/- 1.0        1.4 +/- 0.7       21.3 +/- 2.5       19.3 +/- 2.3   -4.8 (p = 0.628)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7
   4 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2   -8.1 (p = 0.201)
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   5 +AQMIX_memComm             6      124.0 +/- 7.2        4.2 +/- 0.1        1.8 +/- 0.1       16.8 +/- 1.4       15.2 +/- 1.3   -19.2 (p = 0.005)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9
   6 +AQMIX_std                 6     109.2 +/- 12.0        4.0 +/- 0.3        2.0 +/- 0.2       15.6 +/- 1.3       14.0 +/- 1.3   -34.0 (p = 0.000)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8
   7 tr_A_umbra1                6      23.5 +/- 10.3        2.2 +/- 0.2        3.3 +/- 0.2        4.4 +/- 1.5        3.7 +/- 1.3   -119.7 (p = 0.000)
                                   per seed: 1001: 20.7  1003: 31.1  1005: 11.4  1007: 39.1  1009: 15.1  1011: 23.9

### All seeds, Welch vs tr_A_v5_eb
rank run                    seeds             reward             caught           breaches          collected          delivered   vs tr_A_v5_eb
------------------------------------------------------------------------------------------------------------------------------------------------
   1 tr_A_mag1                  6     145.3 +/- 11.8        4.4 +/- 0.6        1.7 +/- 0.4       20.1 +/- 1.5       18.1 +/- 1.4   +10.3 (p = 0.140)
                                   per seed: 1001: 136.0  1003: 163.1  1005: 136.0  1007: 156.9  1009: 143.1  1011: 137.1
   2 +v5A_fl                   12     140.2 +/- 15.4        4.9 +/- 0.9        1.4 +/- 0.6       21.4 +/- 1.8       19.5 +/- 1.6   +5.1 (p = 0.419)
                                   per seed: 1001: 145.3  1003: 162.9  1005: 121.7  1007: 133.1  1009: 157.9  1011: 109.7  1013: 149.6  1015: 132.6  1017: 143.0  1019: 128.6  1021: 149.1  1023: 148.6
   3 tr_A_v5_eb                 6     135.1 +/- 10.3        4.5 +/- 0.5        1.6 +/- 0.3       20.9 +/- 1.4       19.0 +/- 1.2
                                   per seed: 1001: 142.4  1003: 127.3  1005: 131.6  1007: 148.0  1009: 140.4  1011: 120.8
   4 +v4A_std                  12     134.1 +/- 14.7        4.6 +/- 0.8        1.5 +/- 0.5       20.5 +/- 2.3       18.6 +/- 2.1   -1.0 (p = 0.867)
                                   per seed: 1001: 143.4  1003: 123.1  1005: 151.3  1007: 150.4  1009: 144.4  1011: 146.6  1013: 114.7  1015: 147.4  1017: 122.8  1019: 130.0  1021: 123.2  1023: 111.5
   5 +AQMIX_memComm            12      125.3 +/- 6.7        4.3 +/- 0.2        1.8 +/- 0.1       17.0 +/- 1.2       15.4 +/- 1.1   -9.8 (p = 0.071)
                                   per seed: 1001: 113.1  1003: 122.7  1005: 134.0  1007: 129.0  1009: 120.3  1011: 124.9  1013: 115.7  1015: 130.6  1017: 131.2  1019: 121.6  1021: 129.2  1023: 131.2
   6 +AQMIX_std                12     113.0 +/- 13.0        4.0 +/- 0.4        2.0 +/- 0.3       16.0 +/- 1.3       14.5 +/- 1.2   -22.1 (p = 0.002)
                                   per seed: 1001: 129.4  1003: 117.6  1005: 99.2  1007: 106.1  1009: 104.2  1011: 98.8  1013: 119.2  1015: 110.7  1017: 109.2  1019: 143.2  1021: 113.4  1023: 104.6
   7 tr_A_umbra1                6      23.5 +/- 10.3        2.2 +/- 0.2        3.3 +/- 0.2        4.4 +/- 1.5        3.7 +/- 1.3   -111.5 (p = 0.000)
                                   per seed: 1001: 20.7  1003: 31.1  1005: 11.4  1007: 39.1  1009: 15.1  1011: 23.9
```

#### Findings sorted by p-value (`FINDINGS.txt`, first 40 lines)

```
FINDINGS - every comparison, sorted by p-value (most certain first). Generated 2026-12-13 03:53 by dycon4.final_report.

How to read: the effect is (first - second) in S5 episode reward unless stated; 95 % CI = confidence interval of that difference. The p-value is the probability of seeing a difference at least this large if the two arms were truly equal: small p = a certain claim. p < 0.05 is marked SIGNIFICANT; p >= 0.05 means the data cannot separate the arms with these seeds (not that they are equal). Trained arms: Welch's t-test on seed means, all seeds (no outlier removal). Test-time knock-outs: paired t-test on the same checkpoints. No correction for the number of comparisons (about 41 here): treat 0.01 < p < 0.05 as suggestive.

 1. HOMOGENEITY (open problem 3): v5 FL agents head to the same target more often than v4 (fraction of non-carrying pairs; units: fraction, not reward)
    effect +0.44 (0.62 vs 0.18), 95 % CI [+0.40, +0.49], p = 0.0000 -> SIGNIFICANT; Welch, per-seed fractions, seeds 12 vs 12
 2. DyCon_Umbra1 (UMBRA-lite prices) vs v4
    effect -110.52 (23.54 vs 134.07), 95 % CI [-123.31, -97.74], p = 0.0000 -> SIGNIFICANT; Welch, S5, seeds 6 vs 12
 3. DyCon_Umbra1 (agree on prices) vs v5 EB (agree on an assignment)
    effect -111.54 (23.54 vs 135.08), 95 % CI [-124.75, -98.33], p = 0.0000 -> SIGNIFICANT; Welch, S5, seeds 6 vs 6
 4. HOMOGENEITY (open problem 3): v5 EB agents head to the same target more often than v4 (fraction of non-carrying pairs; units: fraction, not reward)
    effect +0.35 (0.53 vs 0.18), 95 % CI [+0.29, +0.40], p = 0.0000 -> SIGNIFICANT; Welch, per-seed fractions, seeds 6 vs 12
 5. DyCon v4 vs COPA (centralised coach, perfect broadcast)
    effect -30.83 (134.07 vs 164.89), 95 % CI [-43.23, -18.42], p = 0.0000 -> SIGNIFICANT; Welch, S5, seeds 12 vs 12
 6. Observation radius 0.2 L beats 0.1 L (v4 mode A)
    effect +20.74 (154.81 vs 134.07), 95 % CI [+11.31, +30.17], p = 0.0004 -> SIGNIFICANT; Welch, S5, seeds 12 vs 12
 7. DyCon v4 beats A-QMIX (the method as a whole: map + radio + consensus + plan)
    effect +21.09 (134.07 vs 112.98), 95 % CI [+9.36, +32.81], p = 0.0012 -> SIGNIFICANT; Welch, S5, seeds 12 vs 12
 8. Generalisation, team size 4 (S4): v4 vs A-QMIX (the 2026-12-04 figure runs)
    effect +25.29 (116.66 vs 91.37), 95 % CI [+12.11, +38.47], p = 0.0019 -> SIGNIFICANT; Welch, S4, seeds 5 vs 10
 9. Mode A (omni view) beats mode B (forward cone) for DyCon v4
    effect +17.12 (134.07 vs 116.95), 95 % CI [+7.70, +26.54], p = 0.0019 -> SIGNIFICANT; Welch, S5, seeds 12 vs 12
10. PLAN as a training signal only (aux plan-aware critic + L_job, never acting) vs v4
    effect -16.64 (117.43 vs 134.07), 95 % CI [-26.31, -6.97], p = 0.0025 -> SIGNIFICANT; Welch, S5, seeds 6 vs 12
11. CONSENSUS at test time: averaging switched off on trained v4 (messages kept)
    effect -2.54, 95 % CI [-3.60, -1.49], p = 0.0026 -> SIGNIFICANT; paired t-test over 5 seeds (same checkpoints), S5
12. Generalisation, 2 simultaneous invaders: v4 vs A-QMIX (the 2026-12-04 figure runs)
    effect +30.02 (149.52 vs 119.50), 95 % CI [+13.31, +46.73], p = 0.0028 -> SIGNIFICANT; Welch, S5_inv2, seeds 5 vs 10
13. Generalisation, 3 simultaneous invaders: v4 vs A-QMIX (the 2026-12-04 figure runs)
    effect +30.36 (155.32 vs 124.96), 95 % CI [+13.27, +47.46], p = 0.0028 -> SIGNIFICANT; Welch, S5_inv3, seeds 5 vs 10
14. PLAN at test time (v5 FL): tau = 0 and z uniform on the trained policy
    effect -6.47, 95 % CI [-9.71, -3.23], p = 0.0036 -> SIGNIFICANT; paired t-test over 6 seeds, S5
15. Generalisation, team size 3 (S3): v4 vs A-QMIX (the 2026-12-04 figure runs)
    effect +19.30 (86.52 vs 67.22), 95 % CI [+7.94, +30.66], p = 0.0045 -> SIGNIFICANT; Welch, S3, seeds 5 vs 10
16. COMMUNICATION at test time: no messages at all on trained v4
    effect -6.15, 95 % CI [-9.46, -2.84], p = 0.0067 -> SIGNIFICANT; paired t-test over 5 seeds (same checkpoints), S5
17. PLAN at test time (v5 FL): job vector z uniform on the trained policy
    effect -2.53, 95 % CI [-4.37, -0.69], p = 0.0166 -> SIGNIFICANT; paired t-test over 6 seeds, S5
18. PLAN at test time (v5 FL): target features tau = 0 on the trained policy
    effect -3.61, 95 % CI [-6.79, -0.44], p = 0.0329 -> SIGNIFICANT; paired t-test over 6 seeds, S5
```


### 23. DyCon v4.2: v4's jobs with belief-row consensus (2026-12-14/15)

*Code `dycon42/` (`explicit.py: V42Agent` over `agent.py: V42LatentAgent`), config `dycon42/config/v42.yaml`, results
`results_v42/`. Design `docs/DYCON42_FEASIBILITY.md` (§3, §9), algorithm card `docs/ALGORITHMS.md` §14. Before the
rename of 2026-12-15 it was called "DyCon v6x" (v4.2 latent was "DyCon v6").*

#### 23.1 How it works

v4.2 keeps everything in v4 except the plan layer. It replaces v4's averaged N × m plan copy with a **claim row** per
agent, fused by the **maximum certainty**.

**Kept from v4:**
- the encoder, the rule-based map and its merge after every round;
- ψ (v4's 46 numbers + 1 per-step priority);
- the GRU with the carried state, the A-QMIX mixer (training only);
- the **5 named jobs** (harvest red / green / blue, intercept, scout) and v4's **availability mask**;
- v4's deterministic decoding: same-colour harvesters take different resources by greedy matching, scouts spread on the guard ring;
- job exploration among the available jobs.

**New:**

| | v4 | v4.2 |
|---|---|---|
| What an agent holds | a copy of the whole plan: N × 5 logits | a claim per known agent: job, certainty p (softmax probability at T = 1), claimant, age |
| Consensus rule | average of the neighbours' copies (warm start α = 0.7) | for each agent, the claim with the largest p · 0.9^age wins (ties: the per-step priority). The own entry is fused too, so a more certain teammate can decide an agent's job |
| Rounds per step | 3 | 3, fixed: 1 fuse; 2 respond and fuse; 3 announce |
| How the own job is chosen | argmax of the own row of the averaged plan | round 0: own proposal π_self (local data); round 2: a response Δ_self that attends over the teammates' claimed jobs, certainties, decoded targets and priority bits. The diagonal after the rounds is the job done |
| Q-head input | h, own job, own target | h, own job, own target, plus **ctx** = attention over the teammates' claims (their intentions) |
| Plan losses | L_acc, L_coh, L_MI, balance, div, cap, value-guided L_job | L_job = CE(own row, π*) with π* = softmax(V(t \| ctx)/β); L_pred = CE(prediction of j, π*_j); L_int (the own job's entry = the entry reached 12 steps later). Each has weight 0.1 |
| Message (N = 5) | 86 numbers | 67 numbers (72 in the last round, which carries π*) |

**Why it should help:**
- Max fusion gives **exact agreement per agent** within K hops; averaging gives only approximate agreement.
- The critic sees what the teammates intend, so "intercept while a teammate surely intercepts" gets the low value the team reward gives it.

**Memory:** replay windows are stored as float16 (19.5 KB per window, against 36 KB for v4). With a full buffer one
training uses about 11.3 GB of host RAM, so 3 can run at once under the 55 GiB guard.

#### 23.2 Results, radius 0.1 L (S5, best_val, 1000 episodes per seed)

**6 seeds (1001–1011).** Paired test against `+v4A_std` on the same seeds (`dycon42.paired`, `results_v42/v42_vs_v4_paired.txt`):

| Seed | v4.2 | v4 | Difference |
|---|---|---|---|
| 1001 | 141.9 | 143.4 | −1.5 |
| 1003 | 154.5 | 123.1 | +31.3 |
| 1005 | 149.8 | 151.3 | −1.5 |
| 1007 | 146.6 | 150.4 | −3.8 |
| 1009 | 158.6 | 144.4 | +14.1 |
| 1011 | 153.1 | 146.6 | +6.5 |
| **Mean** | **150.7** | **143.2** | **+7.5** (sd 13.4, p = 0.23): NOT_WORSE → renamed |

**Same 6 seeds, every method (tier list):**

| Rank | Method | Reward (± sd over seeds) | Defence success | Collected / delivered |
|---|---|---|---|---|
| 1 | COPA | 158.0 ± 17.3 | 84.1 % | 19.3 / 17.3 |
| 2 | **v4.2** | **150.7 ± 6.0** | **80.4 %** | **22.9 / 20.9** |
| 3 | Mag1 | 145.3 ± 11.8 | 70.5 % | 20.1 / 18.1 |
| 4 | v4 | 143.2 ± 10.3 | 77.3 % | 21.7 / 19.8 |
| 5 | A-QMIX memComm | 124.0 ± 7.2 | 69.3 % | 16.8 / 15.2 |
| 6 | A-QMIX | 109.2 ± 12.0 | 65.3 % | 15.6 / 14.0 |

**Against all 12 v4 seeds (Welch):**
- 150.7 vs 134.1, +16.7 (p = 0.004).
- With 1 / 2 outliers removed: 152.5 ± 4.6 vs 138.3, +14.2 (p = 0.006).

**v4.2 latent vs v4.2 vs v4 (the 3 seeds the latent version has: 1001 / 1003 / 1005):**

| Rank | Method | Reward | Defence success | Collected / delivered | Messages per step (M7 bytes) | Best-policy step |
|---|---|---|---|---|---|---|
| 1 | v4.2 | 148.7 | 84.4 % | 22.2 / 20.2 | 15.0 (4573) | 7.10 / 7.00 / 7.10 M |
| 2 | v4 | 139.3 | 75.4 % | 21.3 / 19.4 | 15.0 (4524) | 7.40 / 7.50 / 7.20 M |
| 3 | v4.2 latent | 132.9 | 68.0 % | 21.0 / 19.1 | 17.3 (5322) | 6.80 / 7.40 / 7.50 M |

- The latent version used dynamic rounds, about 3.5 per step.
- **M7 bytes** are computed with the shared v4 formula (`dycon/metrics.py: dycon_comm`), so they do not show v4.2's smaller claim row (67–72 numbers against v4's 86).

#### 23.3 Results, radius 0.2 L (6 seeds, final 2026-12-16; `results_v42/v42_obs02_compare_S5.txt`, `v42_obs02_paired.txt`)

Same seeds 1001–1011, S5, all seeds kept:

| Rank | Method | Reward | Defence success | Collected / delivered | Mean best Val | Best-Val steps |
|---|---|---|---|---|---|---|
| 1 | v4.2 r0.2 | **155.8 ± 3.4** | 91.9 % | 22.6 / 20.5 | 132.6 | 6.1–7.5 M |
| 2 | v4 r0.2 | 155.3 ± 3.9 | 92.2 % | 22.4 / 20.3 | 132.2 | 6.1–7.4 M |

Per seed (v4.2 / v4): 159.7 / 156.5, 160.1 / 152.6, 152.6 / 155.4, 153.8 / 158.0, 155.5 / 149.2, 152.9 / 160.0.

- **Paired v4.2 r0.2 vs v4 r0.2:** +0.5 (sd 6.0, p = 0.85) → **equal**. The +5 of the first 2 seeds did not hold.
- **Paired v4.2 r0.2 vs v4.2 r0.1:** +5.0 (p = 0.15), not significant.
- 15 messages per step for both (M7 4587 against 4534 bytes); about 4.7 h per seed.
- **Reading:** with the larger radius each agent sees most of what matters, so v4.2's better coordination
  adds nothing measurable; its gain is at radius 0.1 (§23.2), where the agents must rely on the messages.
- The chain's outlier rule removed seed 1003 (160.1) for the outlier-removed table (`dycon4/config/excluded_seeds.yaml`).

#### 23.4 Complementary or homogeneous? (`results_v42/v42_homogeneity.txt`; `r_evals/v5fl_plan_vs_behaviour_20261214/pairs_v42_jobs.log`)

| Run | Same-job pairs | All the same job | Distinct jobs | Same-target pairs (free agents) | … of which on a resource |
|---|---|---|---|---|---|
| v4 (12 seeds) | 0.48 | 0.15 | 2.29 | 0.18 | 0.17 |
| **v4.2 (6)** | 0.46 | 0.14 | 2.33 | **0.32** | **0.29** |
| v4.2 latent (3) | 0.33 | 0.03 | 2.78 | 0.48 | 0.19 (home 0.26) |
| Mag1 | — | — | — | — | 0.08 |

v4.2's jobs are as varied as v4's, but **free agents share a resource target more often** (0.29 against 0.17). This
measures declared targets. One possible cause (not yet checked): several agents hold the same harvest job, and the
greedy matching cannot separate them when only one resource of that colour is known. **So v4.2's gain does not come from more complementary targets.** The
open question is whether it comes from the critic's context (knowing the teammates' intentions) or from more decisive
job switching; see the ablations in §23.7.

#### 23.5 Cost

| | v4.2 | v4 |
|---|---|---|
| Training speed | about 460 steps/s per seed with 2 in parallel → 4.6–4.7 h per seed (7.5 M steps) | 5.6 h with 5 in parallel; 4.6 h with 3 in parallel (radius 0.2) |
| Host RAM per training (full buffer) | about 11.3 GB | about 10 GB |
| Replay window | 19.5 KB (float16) | 36 KB |

Training times depend on how many runs share the GPU, so they are not a clean comparison.

#### 23.6 Reading

- **Better than v4:**
  - on the same 6 seeds, +7.5, not significant (p = 0.23);
  - against all 12 v4 seeds, +16.7 (p = 0.004);
  - **more consistent across seeds:** ± 6.0, against ± 10.3 for v4 on the same seeds and ± 14.7 on its 12 seeds;
  - at radius 0.2, ahead on both seeds so far.
- **Where the gain is:**
  - more resources collected and delivered (+1.2 / +1.1 per episode on the same seeds); v4.2 collects the most of every method, COPA included;
  - better defence (80 % against 77 %).
- **Best checkpoints come late** (7.0–7.5 M of 7.5 M), so longer training may still help.
- **The explicit jobs matter:** the same consensus with latent jobs (v4.2 latent) is 16 points lower and failed the homogeneity gate.
- **12 seeds done (2026-12-16):** `+v42A` 144.6 ± 10.2 against v4 134.1 (paired +10.6, p = 0.023).
- **Next:** the v4 ablations repeated on v4.2 (§23.7), in the 2026-12-17 campaign.
- **Best policy GIF:** seed 1009, S5 #0, return 152.1, `r_evals/v42_best_policy_seed1009_S5-0.gif`.

#### 23.7 To do: the v4 ablations and tests, repeated on v4.2 (user, 2026-12-15)

Each arm has 6 seeds (1001–1011), 1 outlier rule, S5 best_val, and a paired test against `tr_A_v42` (or `+v42A`) on the same seeds.

| # | Test | v4 run(s) and result | v4.2 arm |
|---|---|---|---|
| 1 | 12 seeds | `+v4A_std` 134.1 ± 14.7 | `+v42A` **done**: 144.6 ± 10.2, paired +10.6 (p = 0.023); trimmed 147.9 vs 138.3 (Welch p = 0.049) |
| 2 | Observation radius 0.2 L | `+v4A_obs02` 154.8 ± 3.2 | `tr_A_v42_obs02` **done**: 155.8 ± 3.4, equal to v4 r0.2 on the same seeds (p = 0.85) |
| 3 | Radius 0.5 L / unlimited | `tr_A_v4_obs05`, `tr_A_v4_obsinf` (`results_v4/obs_compare_S5.txt`) | `tr_A_v42_obs05`, `tr_A_v42_obsinf` |
| 4 | No consensus | `tr_A_v4_eps0`, `+v4A_noCons` 130.0 (−4.1, p = 0.45) | `tr_A_v42_noCons` **done** 2026-12-17: 152.6 ± 9.8, paired +1.9 (p = 0.70), equal. No claim exchange, each agent keeps its own proposal (maps still merged) |
| 5 | Number of rounds K | `tr_A_v4_K0` 133.0 vs 142.5 (K sweep still open for v4) | K ∈ {0, 1, 2, 5}; K ≥ 2 keeps the respond round. `tr_A_v42_K5` **done**: 150.4 ± 8.0, paired −0.3 (p = 0.95), equal; K ∈ {0, 1, 2} open |
| 6 | When to run consensus | `tr_A_v4_c4` (every 4 steps), `tr_A_v4_cevent` (on events): no significant loss | `tr_A_v42_c4`, `tr_A_v42_cevent` |
| 7 | Memory | `tr_A_v4_gru5`, `_mapS`, `_gru5_mapS`; deployment GRU reset `_gru73` / `_gru37` (−4 / −5, n.s.) | the same 5 arms |
| 8 | Frozen schedules at 5 M | `tr_A_v4_frz5` | `tr_A_v42_frz5` |
| 9 | Plan as an input | `tr_A_v4_noplanQ` 114.7, `tr_A_v4_auxQ` 117.4 | **v4.2-specific:** ctx removed from the Q-head (new flag), and L_pred off |
| 10 | Mode B (ego sensor) | `tr_Bego_v4` 114.9, `+v4B_std` (12), sensor sweep `c30`–`c120`, `r2`, `r325` | `tr_Bego_v42`, then the best sensor setting |
| 11 | Test-time robustness | `results_v4/robustness_S5.txt`: packet loss 0.3 / 0.6 / 0.9, eps0, no map, K0 | the same on the v4.2 checkpoints (`dycon4.evaluate` options) |
| 12 | Test-time plan knockouts | `r_evals/plan_knockout_20261210/` (z uniform, τ = 0, eps0 −2.5) | claims uniform / no ctx / no fusion at test time |
| 13 | Generalisation sets | S3, S4, D3to5, D5to3, Dvar, S5_inv2, S5_inv3 | final evaluations of `+v42A` on every set |
| 14 | Same-radius baselines | `tr_COPA_obs02`, `tr_AQMIX_obs02` | (exist; compared in the obs02 table) |
| 15 | Strategy matrix / homogeneity | done for v4 | done (§23.4); add the same-resource-target diagnosis |

**Campaign 2026-12-17** (plan approved by the user 2026-12-16; `scripts/chain_20261217.sh`, strictly shortest first):
Magnet3 stage 1 (3 seeds; continues to 12 seeds only if the field correlation with `reality.py` is >= 0.8 and S5 >= 134.1),
then tests 4 and 5 as `tr_A_v42_noCons` and `tr_A_v42_K5`, a new arm `tr_A_v42_lmerge` (learned map merge,
`dycon42/lmerge.py`), and the coefficient arms `tr_A_v42_{job,pred,int}{0,2,3}` (λ = 0, 0.2, 0.3; the others at 0.1).
Every v4.2 arm: 6 seeds, paired against `tr_A_v42`.

**Campaign 2026-12-17 results** (finished 2026-12-23 04:09; `docs/campaign_20261217_summary.txt`; S5, 6 seeds, paired vs `tr_A_v42` 150.7 ± 6.0 on the same seeds; WORSE = negative and p < 0.05):

| Rank | Arm | Reward | Paired diff | p | Decision |
|---|---|---|---|---|---|
| 1 | `tr_A_v42_noCons` (no claim exchange) | 152.6 ± 9.8 | +1.9 | 0.70 | equal |
| 2 | `tr_A_v42` (reference) | 150.7 ± 6.0 | – | – | – |
| 3 | `tr_A_v42_K5` | 150.4 ± 8.0 | −0.3 | 0.95 | equal |
| 4 | `tr_A_v42_job2` | 149.3 ± 9.7 | −1.4 | 0.75 | equal |
| 5 | `tr_A_v42_int2` | 148.6 ± 11.1 | −2.2 | 0.70 | equal |
| 6 | `tr_A_v42_job3` | 148.3 ± 12.3 | −2.4 | 0.72 | equal |
| 7 | `tr_A_v42_pred2` | 145.6 ± 13.6 | −5.1 | 0.47 | equal |
| 8 | `tr_A_v42_pred0` | 145.5 ± 8.1 | −5.2 | 0.27 | equal |
| 9 | `tr_A_v42_lmerge` (learned map merge) | 144.5 ± 4.6 | −6.2 | 0.14 | equal |
| 10 | `+v4A_std` (v4) | 143.2 ± 10.3 | −7.5 | (Welch 0.16) | – |
| 11 | `tr_A_v42_job0` | 141.1 ± 14.4 | −9.7 | 0.14 | equal |
| 12 | `tr_A_v42_pred3` | 140.9 ± 10.8 | −9.9 | 0.15 | equal |
| 13 | `tr_A_v42_noMap` (claims on, no map sharing; added by the user 2026-12-18) | 138.1 ± 10.4 | −12.6 | 0.077 | equal (5 of 6 seeds worse) |
| 14 | `tr_A_v42_int3` | 136.0 ± 14.0 | −14.7 | 0.048 | **WORSE** |
| 15 | `tr_A_v42_int0` | 135.7 ± 15.6 | −15.0 | 0.034 | **WORSE** |

Magnet3 stage 1: **STOP** (field corr 0.40 < 0.8, S5 77.6 < 134.1; seeds 88.4 / 103.6 / 40.7); stage 2 not run.

Reading: v4.2's gain over v4 comes from **map sharing** (noMap −12.6), not from the claim exchange (noCons +1.9) or more
rounds (K5 −0.3); the learned map merge does not beat freshest-wins (−6.2, n.s.). Of the coefficients only λ_int matters:
both 0 and 0.3 are significantly worse than 0.1, so the intent loss has a sweet spot near 0.1; λ_job and λ_pred are flat
within noise on 6 seeds (0.1 stays the default).

**Not repeated:** multi-invader map and mode B with several invaders (postponed for every version).

**Order** (suggested, under the shared lock, 3 at once):
1. 4, 5 and 6 (the consensus questions);
2. 9 (what the ctx is worth);
3. 3 and 10;
4. 7 and 8;
5. 11–13, which are evaluations only and need no training.

### Appendix A. Default hyperparameters

| Group | Value | Source |
|---|---|---|
| Arena | L = 6.5 m (2 sim), $\rho_o$ = 0.1 L, $r_c$ = 0.4 L, 145 steps, 5 actions | brief |
| Teams | training 3–5 fixed (brief: 2–4 with events); test S3–S5, D-sets | user / brief |
| Channel | loss $U(0,0.3)$, delay {0,1,2} per episode | brief |
| Network | H = 128, 4 heads, m = 3, $d_\psi$ = 8, q-read context 32 | brief / assumption |
| Consensus | K = 3, α = 0.7, ε = 0.5, $\varepsilon_{loc}$ = 0.5, $\tau_{exp}$ = 3, $T_r$ 1.0 → 0.3 linear | brief / assumption |
| Losses | $\lambda_a$ = 0.01, $\lambda_m$ = 0.001, $\lambda_c$ = 0.01, $\eta_H$ = 0.1, window T = 4, coherence off 4 steps after events, $\lambda_{bal}$ = 0.01, $\lambda_t$ = 0.01 | brief / user |
| Plan losses (new) | sharp, τ = 0, $\lambda_{div}$ 0.087 (A) / 0.10 (B), $\lambda_{cap}$ 0.024 / 0.029, cap 0.5, invader gate, warm-up 25 % | user, calibrated |
| Training | 7.5M steps (brief: 5M), 8 envs, RMSprop 3e-4 (α 0.99, ε 1e-5), batch 256, buffer 1e5, γ 0.99, clip 10, target every 200 updates, ε 1.0 → 0.05 exponential | brief / user |
| COPA | coach period 4, strategy 128, $\lambda_{VI}$ = 0.001, batch 512 | COPA |
| Mixer | hypernet hidden 128, embedding 128 | COPA |
| Mode B | 120°, 1.126 m (equal area), $p_d \sim U(0.7,1)$, $\sigma \sim U(0, 0.05L)$, delay 1–2, tracks 5 steps | brief / assumption |
| Evaluation | Val `val35` 200 episodes for selection; 1000 episodes per test set; greedy; bootstrap 10 000 | user |

### Appendix B. File map

| Topic | File |
|---|---|
| Environment, reward | `copa/environment/mpe84.py`, `dycon/env/dynamic_env.py`, `dycon/env/scenario.py` |
| Radio | `dycon/comm.py` |
| Mode B sensing | `dycon/env/sensing.py`, `docs/agent_perception.md` |
| DyCon agent / consensus / ψ read | `dycon/modules/agent.py`, `consensus.py`, `inbox_read.py`, `encoder.py` |
| DyCon losses and learner | `dycon/modules/losses.py`, `dycon/learner.py` |
| Baselines | `copa/modules/agent.py`, `coach.py`, `mixer.py`, `q_learner.py`, `dycon/baselines.py` |
| Configuration and schedules | `dycon/config/dycon.yaml`, `dycon/config.py` |
| Evaluation metrics | `dycon/eval_metrics.py`, `docs/eval_metrics.md` |
| DyCon v4.2 / v4.2 latent | `dycon42/explicit.py`, `agent.py`, `belief.py`, `install.py`, `paired.py`, `homogeneity.py`; configs `dycon42/config/v42.yaml`, `v42_obs02.yaml`, `v42_latent.yaml`; `docs/DYCON42_FEASIBILITY.md` |
| Magnet2 (standby) | `dycon_mag2/`, `r_evals/mag2_field_20261214/` |
| RAM guard | `scripts/host_ram_guard.sh` (host, 55 GiB), `scripts/ram_probe.sh` |
| Commands | `docs/COMMANDS.md` |

<!-- research-log:end -->

---

## Appendix A2. Sentences replaced in Parts 1 to 7

The Parts are corrected in place (user, 2027-01-01). The replaced text stands here word for word, with the date and the reason.

### 2027-01-01, after the reviews of 2026-12-27 (`_review/2026-12-27_*`)

**Contents** (line 15 in commit `2986b33c`): heading 1.7 changed.

```text
  - [1.7 Why v4.3 is the clean test of "is learning the consensus itself necessary"](#17-why-v43-is-the-clean-test-of-is-learning-the-consensus-itself-necessary)
```

**Part 1** (line 247 in commit `2986b33c`): v4.3 changes three things at once, so it is not a clean test.

```text
- **v4.3** (a fixed rule with a proof of agreement) is the clean test of whether the agreement must be learned at all
  (§1.7). Result (2026-12-27): 139.6 against 150.7, −11.1 (p = 0.086); no answer at 6 seeds (Part 6.15).
```

**Part 1.4** (line 317 in commit `2986b33c`): the messages and inputs are not the same.

```text
`tr_AQ_comm` has **the same information as DyCon v4**: the same map rule, the same merged maps, the same teammate
positions, held colours and characteristics. What it lacks is a plan, a consensus and the target decoding. So
```

**Part 1.5.1** (line 476 in commit `2986b33c`): on all 12 seeds the gain is borderline.

```text
- **v4 beats communication alone on the same seeds.** On the 5-seed campaign v4 is +18.7 above `tr_AQ_comm`
```

**Part 1.5.1** (line 478 in commit `2986b33c`): strongest comparison was missing.

```text
  +10.8 (p = 0.022); on all 12 seeds it is +8.8 (p = 0.079) (`noplanq_compare_S5.txt`, all three sections).
```

**Part 1.5.4** (line 608 in commit `2986b33c`): noPred has been trained since.

```text
predictions instead, `noPred` (`dycon42/config/v42_noPred.yaml`), is configured but has no result file. Its result says that, given merged maps and the
```

**Part 1.5.6** (line 658 in commit `2986b33c`): see 1.4.

```text
| v4 beats the same information without a plan (`AQ_comm` / `memComm`) | +18.7 (p = 0.019, 5 seeds); +19.2 (p = 0.005, same 6 seeds); +8.8 (p = 0.079, 12 seeds) | likely; weaker on 12 seeds |
```

**Part 1.5.6** (line 662 in commit `2986b33c`): other tests and the history of the comparison were not stated.

```text
| v4.2 beats v4 | paired +10.6, p = 0.023 (12 seeds); +0.5, p = 0.85 at 0.2 L | yes at 0.1 L, from fewer bad seeds; not at 0.2 L |
```

**Part 1.6** (line 673 in commit `2986b33c`): a hypothesis was written as a result.

```text
2. **Prediction substitutes for agreement when the observations are shared.** Once the maps are merged and every robot
   knows its teammates' positions, carried items and skills, a learned predictor of their jobs reaches the same plan
   most of the time. Exchanging claims then mostly repeats what each robot could already infer. The claim exchange
   should matter more where the predictions are poor: in the robot's blind spots, after a join or a leave, or with
   heterogeneous robots whose skills are not shared.
```

**Part 1.7** (line 692 in commit `2986b33c`): v4.3 changes three things at once.

```text
### 1.7 Why v4.3 is the clean test of "is learning the consensus itself necessary"
```

**Part 1.7** (line 734 in commit `2986b33c`): v4.3 changes three things at once.

```text
| v4.3 against v4.2 noCons (152.6) | a guaranteed agreement against no exchange at all, with the same learned predictions: the cleanest available measure of what *agreeing* adds over *predicting* |
```

**Part 2** (line 989 in commit `2986b33c`): v4.3 is trained; outdated.

```text
  training (`dycon43/install.py:126-138`), and v4.3 has not been trained (`docs/ALGORITHMS.md:914`).
```

**Part 3** (line 1572 in commit `2986b33c`): the paired test has almost no advantage here.

```text
  It removes the seed effect shared by two runs (same seed, same episodes) and is the main test for the v4.2 and v4.3
```

**Part 4** (line 1696 in commit `2986b33c`): see 1.4.

```text
  `+AQMIX_memComm`). **Why:** `+AQMIX_memComm` has the same memory and the same information as DyCon v4; only the plan,
```

**Part 4.5** (line 1852 in commit `2986b33c`): the reason was a hypothesis that the data do not confirm.

```text
vector over the teammates' claims. **Why** (Research log §23.1): max fusion gives exact agreement per agent within
the hops covered, where averaging gives only approximate agreement; and the critic should see what the teammates
```

**Part 4.5** (line 1922 in commit `2986b33c`): the labels miss almost every pick-up.

```text
- $\mathcal L_{int}$: the likelihood that the own job's decoded entry is the entry actually reached 12 steps later
  (`:413-424`). It grounds the claim in what the agent then does.
```

**Part 4.5** (line 1958 in commit `2986b33c`): outdated status.

```text
- `noMap` (user arm added to campaign 2026-12-17 on 2026-12-18, **training now**): `v4.share_map: false`, so each agent
```

**Part 4.5** (line 1970 in commit `2986b33c`): outdated status.

```text
  $\lambda_{job}$, $\lambda_{pred}$, $\lambda_{int}$ ∈ {0, 0.2, 0.3}; done, Part 6.13; `archive/scripts/chain_20261217.sh:103-112`), and the planned chain arms
  `noGRU`, `noMem`, `noPred`, `flatCert` ($p = 1$ for every claim), `noCtxQ`, `vdn` (`scripts/chain_ablations_20261217.sh`,
  not started).
```

**Part 5** (line 2393 in commit `2986b33c`): outdated status.

```text
  `dycon42/config/v42_noMap.yaml` in the live tree), training now. The arm without map **memory** (map lifetimes 0)
  is called `noMapMem` on this branch (`dycon42/config/v42_noMapMem.yaml`) and has not been trained. Neither has a
```

**Part 5.1** (line 2423 in commit `2986b33c`): the assumption has been checked.

```text
  assumption is not checked. Where both tests exist, both are given.
```

**Part 5.1** (line 2433 in commit `2986b33c`): user decision of 2027-01-01 (Q30).

```text
- Every table states whether it is "all seeds" or "trimmed". **The all-seeds table is the main result**
  (Research log §15); the trimmed table is a sensitivity check.
```

**Part 5.2** (line 2580 in commit `2986b33c`): 3-seed numbers replaced by 12 seeds.

```text
   coach sees the whole state, so it is an information advantage, not a better learner. The task numbers say where
   it shows. COPA lets fewer invaders reach home (0.9 against 1.3 for v4.2 and 1.5 for v4) but **collects fewer
   resources than v4.2** (19.9 against 22.1). Its remaining advantage is therefore in how much each pick-up pays:
   on the 3-seed runs, COPA's mean skill per pick-up was 0.651 against 0.554 for DyCon, because a global view can
   send each robot to the colour it is good at (Research log §10.5). A decentralised team picks what is near.
```

**Part 5.3** (line 2636 in commit `2986b33c`): "removes the bad runs" is more than the data show.

```text
  seeds where v4 scored 123.1, 122.8 and 111.5. Where v4 trained well (143–151), v4.2 is within a few points. So
  v4.2's main effect is to **remove v4's bad runs**, which is why its seed std is lower (10.2 against 14.7). Its best
  seed (158.6) is also above v4's best (151.3), so the ceiling moved too, but less.
```

**Part 5.6** (line 2755 in commit `2986b33c`): wrong: the configuration trains with 3 to 5.

```text
The models are always **trained with 5-agent teams** and one invader. S3 and S4 test them with 3 and 4 agents;
```

**Part 5.6** (line 2790 in commit `2986b33c`): wrong: the configuration trains with 3 to 5.

```text
  defend less. No method collapses although none was trained with 3 or 4 agents. v4.2's defence success falls from
```

**Part 5.10** (line 2947 in commit `2986b33c`): see 1.4; v4.2 against memComm was missing.

```text
| 8 | v4's plan and consensus beat the same information without them (`+AQMIX_memComm`) | +8.8, Welch p = 0.079 (all); p = 0.022 (trimmed); p = 0.005 (first 6) | **borderline** |
```

**Part 5.10** (line 2953 in commit `2986b33c`): one collapsed seed had been left out after the result.

```text
| 14 | Full observation with memory is the ceiling of this task | `tr_AQF_mem` 177.8 against v4 142.5, +35.3, Welch p = 0.001 (4 v 5) | **solid for the gap**, small n (§5.2, 5-seed table) |
```

**Part 5.10** (line 2954 in commit `2986b33c`): outdated status.

```text
| 15 | v4.2's hand-coded map merge beats a learned merge | lmerge −6.2, paired p = 0.139 (6) | **not significant**; the no-map-sharing arm is still training (status 15:03; it has finished, row 16) |
```

**Part 5.11** (line 2993 in commit `2986b33c`): outdated status.

```text
    or multi-invader-map results for v4.2; **no results at all for v4.3**. The 2026-12-17 campaign (v4.2 noMap, K5 and
    the coefficient arms) is still running (`r_evals/campaign_20261217/week_2026-12-18.md`); its results belong to
    Part 6 when they arrive.
```

**Part 6.1** (line 3077 in commit `2986b33c`): the seed effect is not shared between runs.

```text
  knockouts (the same checkpoint evaluated twice). Pairing removes the seed effect, which dominates: the per-seed
```

**Part 6.13** (line 3714 in commit `2986b33c`): the loss did not do what the arms were meant to test.

```text
- **The intent loss is the lead to follow.** Its two outer values are the two largest losses (about −15) and its middle value
  (0.2) costs nothing (−2.2). That is the shape of an optimum near 0.1 to 0.2, but it rests on 6 seeds per arm, and a
  jump from −2.2 at 0.2 to −14.7 at 0.3 is steep. It needs more seeds before it counts as a result.
```

**Part 6.14** (line 3740 in commit `2986b33c`): outdated status.

```text
| 11-12 | Test-time robustness and knockouts | §6.2, §6.4 | not started (evaluation only, needs no training) |
| 13 | Generalisation sets (S3, S4, D3to5, D5to3, Dvar, S5_inv2, S5_inv3) | Part 5.6 | not started |
```

**Part 6.15** (line 3778 in commit `2986b33c`): 6 seeds were compared with 12.

```text
   points and falls below A-QMIX with memory and radio (125.3 on 12 seeds). It is used in training only, so it costs nothing at execution.
```

**Part 6.16** (line 3910 in commit `2986b33c`): job conflicts are recorded.

```text
sizes, radii and seed counts**: no 6-seed arm detects a loss below about 9-14 points (§6.1), and none of the
agreement ablations has been measured for agreement-specific benefits such as fewer conflicting targets, which
`dycon42/homogeneity.py` measures and the reward alone may hide. Second, the largest single effects (radius, global view) are properties of the task's information
```

**Part 7.1** (line 3943 in commit `2986b33c`): outdated status.

```text
   not the exchange of claims. The candidates are the map sharing (arm `noMap`, training now), the learned proposals
```

**Part 7.2** (line 3981 in commit `2986b33c`): user decision of 2027-01-01 (Q26).

```text
| 11 | The v4 ablations repeated on v4.2, 15 tests (Research log §21, §23.7) | **partly answered** | done: 12 seeds, radius 0.2 L, noCons, lmerge, homogeneity. Training: noMap. Queued: K5, 9 coefficient arms. Not started: tests 3, 6, 8, 10-13 (table in §7.7.6). Update 20:12 JST: noMap done (−12.6, paired p = 0.077, Welch p = 0.033; §6.10); K5 training; 9 coefficient arms queued. Update 2026-12-23: K5 and the 9 coefficient arms done (Parts 6.10, 6.13) | Part 6.14 |
```

**Part 7.2** (line 3987 in commit `2986b33c`): user decisions of 2027-01-01.

```text
| 17 | Multi-invader map; mode B with several invaders (Research log §21) | **postponed** (user, 2026-12-07) | one invader slot (`dycon4/tasks.py:77-84`); mode B refuses `n_invaders > 1` (`dycon/env/dynamic_env.py:203-205`) | §7.5 |
| 18 | Agents are penetrable in training (Research log §21; user, 2026-12-12) | **open, not started** | soft MPE contact: `contact_force` 1e2, `contact_margin` 1e-3 (`copa/multiagent-particle-envs/multiagent/core.py:140-141`, `get_collision_force` at `:237`) | §7.5 |
```

**Part 7.2** (line 4005 in commit `2986b33c`): user decisions of 2027-01-01.

```text
| 30 | **An agent's own skills never reach its own decision** in v4.2, v4.3 and v4.4 (user, 2026-12-23; found by the reviews in `_review/`) | **open**: cause known, a one-setting fix exists, not trained | §7.3.8 |
| 31 | **The labels of the intent loss `L_int` miss 98 to 99 % of the pick-ups** (reviews of 2026-12-23, M4; code checked): a resource moves elsewhere in the step in which it is taken, so the label never finds it (`dycon42/install.py:67-74`) | **open**; the λ_int arms (Part 6.13) do not test what they were meant to test | Part 6.13 |
```

**Part 7.2** (line 4008 in commit `2986b33c`): user decisions of 2027-01-01.

```text
| 33 | Paper ladder: what do the robots send in the first communication step, before they have a map? (user, 2026-12-27; the A-QMIX radio arm sends the map, `dycon4/aqmix_comm.py`) | **open, user decision** | Part 6.8 |
| 34 | Paper ladder: which hard-coded consensus stands before the learned one, v4.3's rule or v4's averaging? (user, 2026-12-27) | **open, user decision** | Part 4.4, 4.6 |
```

**Part 7.3.2** (line 4089 in commit `2986b33c`): outdated, and job conflicts are recorded.

```text
- Whether a *fixed* agreement is as good as a learned one. No fixed agreement has ever been trained. v4.3 is that
  arm (Part 1.7).
- Whether agreement helps under the conditions it was built for: joins and leaves, several invaders, a worse radio.
  None has been tested with a consensus ablation (Part 1.6, point 6).
- Whether agreement improves things that reward does not show at n = 6: fewer conflicting targets, fewer job
  switches, a lower `cons_disagree`. No arm has recorded these (§7.7.3).
```

**Part 7.3.2** (line 4096 in commit `2986b33c`): v4.3 and noCons differ in more than the agreement.

```text
**The cleanest available comparison** is v4.3 against v4.2 noCons (152.6). Both have the same learned predictions;
one has a guaranteed agreement and the other has no exchange at all. A difference there would measure what *agreeing*
adds over *predicting* (Part 1.7, outcome table).
```

**Part 7.3.5** (line 4184 in commit `2986b33c`): half of the gap is not about information of the world.

```text
COPA's coach sees the whole state, so the gap is an information gap, not a learning gap (Research log §10.5; Part
```

**Part 7.3.5** (line 4189 in commit `2986b33c`): done on 12 seeds.

```text
Since a pick-up pays 10 × the agent's skill for that colour (Research log §2.4), COPA's remaining lead must come from
defence and from **which** resource each agent picks. On the 3-seed runs of 2026-11-24, COPA's skill per pick-up was
0.651 against DyCon's 0.554 (Research log §10.5).

**Open.** The skill-per-pick-up decomposition of Research log §10.5 has not been redone for v4 or v4.2 on 12 seeds.
It is an evaluation-only step (§7.7.5). It would say how much of the remaining 20 points is colour choice (which needs
knowing *other* agents' skills and *far* resources: information a claim exchange could carry) and how much is
defence (which needs seeing the invader early: perception). At 0.2 L, COPA (3 seeds) is no longer ahead of v4.2:
146.4 against 154.9, Welch p = 0.329 (Part 5.4). That points at perception, with the caveat of §7.3.7, item 2.
```

**Part 7.3.8** (line 4243 in commit `2986b33c`): v4's scorer reads the skills and v4 still chooses colours at random.

```text
  (`dycon42/agent.py:217`). The response and the Q-head do not read them either. The skills were lost in that step.
```

**Part 7.3.8** (line 4266 in commit `2986b33c`): user decision of 2027-01-01.

```text
**Test proposed, not scheduled.** v4.2 with `v4.c_in_encoder: true` and nothing else changed, 6 seeds, paired against `tr_A_v42`
(about 11 h). If the reward rises clearly, v4.3, v4.4 and the v4.2 ablations need the setting too, because all of them train
without it.
```

---

## Appendix B. File map (layout of 2026-12-18)

This appendix says where everything is: the code (which package holds which method, and why the code is split that
way), the results (the new three-root layout that replaces the eight old result roots), and how to get from a run
tag or an old path to the files. It ends with the default hyperparameters of v4, v4.2 and v4.3, each with the config
line it comes from (B.10); the old table of 2026-12-07 is kept unchanged in Research log, "Appendix A. Default
hyperparameters".

**State on 2026-12-18.** The code layout described here is the one of branch `reorg-v43` (this worktree,
`src/marl-copa/`). The results layout is **planned, not applied**: it is applied once, after campaign 2026-12-17, by
`scripts/oneoff/reorganize_20261217.py --apply`, which `archive/scripts/after_campaign_20261217.sh` starts (its step 3). Until
then the live tree still has the old folders (`results/`, `results_v4/`, `results_v42/`, `results_v5/`,
`results_mag1-3/`, `r_evals/`). Every new path below comes from the dry run
`scripts/oneoff/reorganize_20261217_dryrun.txt` (made 2026-12-18 01:26; its header line 1), and the old path is given
in parentheses, as in the rest of the report. Runs and files created after the dry run (the later arms of campaign
2026-12-17 and the ablation chain) are not in it; their place follows from the script's rules (B.5.4) and is marked
"by rule".

**Why a file map at all.** The project grew one package per method version (`dycon/` → `dycon4/` → `dycon42/` →
`dycon43/`), each patching the one below instead of editing it, and one result folder per version. A reader who opens
`dycon42/train.py` and finds 19 lines, or looks for `tr_A_v42` and finds it in `ablations/v4.2/_reference/data/`, needs
to know why. This appendix gives the reasons along with the places.

---

### B.1 The tree at a glance

```
src/marl-copa/
├── copa/                  COPA author code (A-QMIX, COPA, MPE); baselines run it unmodified
├── support/               experiment toolkit around COPA (python -m support ...); configs/ = its YAML files
├── dycon/                 DyCon v1-v2 + everything later versions reuse (env, radio, trainer, learner, evaluation,
│                          dashboards, paths.py = the results layout)
├── dycon4/                DyCon v4 (explicit jobs, map, averaged plan) + fair A-QMIX baselines + report tools
├── dycon42/               DyCon v4.2 (claim tables, max fusion, learned response) + its ablation configs
├── dycon43/               DyCon v4.3 (v4.2 without the learned response; fixed max rule with a proof)
├── archive/
│   ├── v5/                dycon5/ (v5 EB/FL) + the v4.2-latent config, test and chain (frozen, not importable)
│   ├── mag/               MAGNET_IMPLEMENTATION.md (Mag1-3 record; their code is deleted)
│   ├── pre-v4/            after --apply (v5/ and mag/ too): media/ + data/ of the archived results
│   ├── markers/           after --apply: old marker files
│   └── MOVES.tsv          after --apply: old → new path of every moved or deleted item
├── results/               README.md now; after --apply: results/<YYYY-MM-DD>_<label>/{media,data}/
├── ablations/             after --apply: ablations/<method>/<ablation>/{media,data}/
├── scripts/               chains, dashboards, evaluation wrappers, host-side guards; oneoff/ = one-time scripts
├── tests/                 shared unit tests (unittest); each dycon4x package also has tests/
├── docs/                  report, algorithm cards, plans, figures
└── ros2_go2/              ROS2 package for deployment on a Unitree Go2 (scripts/export_policy.py exports to it)
```

`results_v4/` is still in this worktree as a tracked folder (git lists 9028 files under it; `git ls-files`). The
`.gitignore` ignores `/results_*/` (`.gitignore:35-36`, "old result roots until the reorganization script has moved
them"), which stops new files there from being added; the files already tracked stay tracked until the move.

---

### B.2 Why the code is layered, and how a version is plugged in

**The rule: never edit the version below.** Each method package plugs itself into `dycon/` by monkey-patching at import
time and edits no file of the packages below it (`dycon4/install.py:1`, "no file in dycon/ edited";
`dycon42/install.py:1`, `dycon43/install.py:1`, "no file edited"). The reason is reproducibility: every v2 run still
loads as v2, every v4 run as v4, because the base code and the base config are unchanged; a new version only adds a
config section that is off by default (`dycon4/config/defaults.yaml:4` `enabled: false`;
`dycon42/config/defaults.yaml:9`; `dycon43/config/defaults.yaml:3`).

**The chain of installs.** `dycon43.install` first applies `dycon42.install`, which first applies `dycon4.install`
(`dycon43/install.py:3`, `dycon42/install.py:3`). Each install does the same four things for its version:
1. adds its config section to `dycon.config.load` (`dycon4/install.py:7-8`, `dycon42/install.py:4-6`,
   `dycon43/install.py:4-5`);
2. sets its results root through `dycon.paths.results_root('<label>')`: `$DYCON_RESULTS_ROOT` if set, else
   `results/<today>_v4|v4.2|v4.3/data` (`dycon4/install.py:9-12`, `dycon42/install.py:7-8`, `dycon43/install.py:6-7`);
3. replaces the agent factory: `dycon4.agent.V4Agent` when `cfg.v4.enabled`, `dycon42.explicit.V42Agent` when
   `cfg.v42.enabled`, `dycon43.agent.V43Agent` when `cfg.v43.enabled` (`dycon4/install.py:13-14`,
   `dycon42/install.py:9-10`, `dycon43/install.py:8`);
4. rewrites child commands `-m dycon.X` (and the older packages' `-m ...X`) to its own entry module, so a Val worker or
   a final evaluation started by the trainer runs with the same patches (`dycon4/install.py:15-16`,
   `dycon43/install.py:30-39`).

This is why `dycon43/train.py`, `run_seeds.py`, `final_eval.py`, `evaluate.py` and `periodic_eval.py` are 16-20 lines
each (`wc -l dycon43/*.py`): they call the install, then the `dycon` entry point. **Consequence for the reader:** the
training loop, the learner, the replay buffer and the evaluation of every DyCon version are in `dycon/`; a version
package holds only its agent, its consensus, its config and its extra losses. **Consequence for running:** always start
a version through its own package (`python3 -B -m dycon42.train`, not `dycon.train` with a v4.2 config), because the
vanilla tools reject the unknown config sections (`dycon4/install.py:11-12`).

**Inheritance of the agents.** `V43Agent(V42Agent)` (`dycon43/agent.py:30`) builds v4.2 and then deletes the learned
response (`del self.delta`, `dycon43/agent.py:37`), so every other module keeps v4.2's seeded initialisation;
`V42Agent(V42LatentAgent)` (`dycon42/explicit.py:31`) puts v4's explicit jobs on the claim-table agent;
`V42LatentAgent(V5Agent)` (`dycon42/agent.py:70`) starts from the archived v5 build, copied into
`dycon42/v5_agent.py` so that v4.2 does not import the archive (`dycon42/v5_agent.py:1`; also `dycon42/jobs.py:1`).
This is why every v4.2 and v4.3 config still says `v5: enabled: true, job_mode: latent` (`dycon42/config/v42.yaml:8-10`,
`dycon43/config/v43.yaml:13-15`): it selects the build path, not v5's method.

---

### B.3 Code packages, one by one

#### B.3.1 `copa/`: the author code of the baselines

COPA's code at author commit `b7c4d19` (`copa/README.md:5`; hashes of every file in `copa/UPSTREAM.json`). The
A-QMIX and COPA baselines run these modules unmodified (`copa/README.md:5-7`): `modules/agent.py` (per-agent attention
Q-network with GRU), `modules/attention.py` (masked multi-head attention), `modules/mixer.py` (monotonic A-QMIX mixer,
also used by every DyCon version unless the `vdn` arm), `modules/coach.py` (COPA's coach and VI term),
`modules/q_learner.py`, `modules/replay_buffer.py`, the task `environment/mpe84.py` and the particle engine
`multiagent-particle-envs/`. One file is **not** author code: `modules/consensus.py`, a project addition
(`copa/README.md:8`). `dycon/paths.py:28-48` (`setup`) puts `copa/` and the MPE folder on `sys.path`, because the author
code uses top-level imports (`dycon/paths.py:1-11`).

#### B.3.2 `support/` and `configs/`: the original experiment toolkit

`support/` is the toolkit built around the unchanged COPA code before DyCon existed (`support/__init__.py:1`), run as
`python3 -m support {train,evaluate,plot,summarize}` (`support/__main__.py:15`). It is still used for two things:
`support.runtime.install_baselines_interface` (the in-memory stand-in for the two OpenAI Baselines classes COPA imports,
`dycon/paths.py:44-46`) and the method names (`copa/README.md:21`, `support/common.py`). The top-level `configs/`
(`experiment.yaml`, `consensus.yaml`, `reproduce_copa.yaml`, `smoke.yaml`) are its YAML files;
`configs/reproduce_copa.yaml:1-3` is deliverable 1 of the brief (reproduce COPA / A-QMIX in the original environment).
No DyCon run reads them.

#### B.3.3 `dycon/`: DyCon v1-v2 and the shared machinery

`dycon/README.md:5`: "This package holds DyCon v1, v1.5 and v2 and the parts that every later version reuses."

| Area | Files | What is there |
|---|---|---|
| Environment | `env/dynamic_env.py`, `env/scenario.py`, `env/sensing.py`, `env/multi_invader.py`, `env/vec_env.py` | joins / leaves, characteristics, mode-B cone, several invaders (evaluation only), vectorised envs (Part 3) |
| Scenario sets | `scenarios/*.json`, `scenarios/MANIFEST.json`, `generate_scenarios.py` | the frozen sets val, val35, S3, S4, S5, D3to5, D5to3, Dvar, the slow variants, S5_inv2, S5_inv3 |
| Radio | `comm.py` | loss, delay, message bytes (M7) |
| v2 agent | `modules/agent.py`, `modules/consensus.py`, `modules/encoder.py`, `modules/inbox_read.py`, `modules/losses.py` | the v2 plan consensus; `modules/consensus.py` also holds the row bookkeeping (`prepare`, `select_inbox`, `join_hidden`, `expire`) that v4.2 and v4.3 still call (`dycon42/agent.py:205, 249, 252, 307`; `dycon43/agent.py:136`) |
| Training | `train.py`, `run_seeds.py`, `learner.py`, `rollout.py`, `config.py`, `config/dycon.yaml`, `baselines.py`, `methods.py`, `jobs.py`, `val_worker.py`, `fast.py` | the trainer of every method, A-QMIX and COPA included (`dycon.train --method aqmix|copa`, `dycon/README.md:5`) |
| Evaluation | `evaluate.py`, `final_eval.py`, `periodic_eval.py`, `eval_metrics.py`, `metrics.py`, `aggregate_final_eval.py`, `export.py` | final evaluation on the stored sets (`docs/eval_metrics.md`) |
| Dashboards, renders | `dashboard.py`, `eval_dashboard.py`, `launch_dashboards.py`, `render.py`, `render_perception.py`, `strategy.py`, `progress.py`, `runmeta.py` | training dashboard, final-evaluation dashboard, GIFs, strategy matrix |
| Diagnostics | `diagnose_events.py`, `diagnose_isolation.py`, `diagnose_plan.py`, `plan_ratios.py`, `readout.py`, `reconnect.py`, `grid_search.py` | v2-era analyses (`docs/diagnosis_*.md`) |
| Layout | `paths.py` | results roots, `find_run`, `moved`, `media_dir` (B.9) |

#### B.3.4 `dycon4/`: DyCon v4, the fair baselines, the report tools

| Role | Files |
|---|---|
| v4 method | `agent.py` (map in ψ, consensus on 5 job types, Q-head on `[h; z; τ]`), `consensus.py` (α-EMA initial plan, K rounds of logit averaging), `tasks.py` (job types, explicit landmark map, map merge `tasks.py:178`, deterministic decoding `tasks.py:275`) |
| v4 arms | `agent_noplan.py` (noplanQ), `agent_auxq.py` (auxQ); configs `config/v4_*.yaml` (eps0, c4, cevent, gru5, gru37, gru73, mapshort, gru5_mapshort, noplanq, auxq) |
| Fair baselines | `aqmix_comm.py` (A-QMIX + carried GRU, + own map, + v4's radio); configs `config/aq_gru.yaml`, `aq_mem.yaml`, `aq_comm.yaml`, `aqf_mem.yaml`, `aqf_comm.yaml` |
| Entry points | `train.py`, `run_seeds.py`, `evaluate.py`, `final_eval.py`, `periodic_eval.py`, `install.py`, `dashboard.py`, `launch_dashboards.py`, `scripts/{train,final_eval,dashboard}_v4.sh` |
| Report tools used by every version | `compare.py` (tier lists, Welch; `find_run` at `compare.py:26`), `outliers.py` (the k seeds farthest from the median), `config/excluded_seeds.yaml` (seeds left out of every mean, with the reason), `robustness.py` (test-time knockouts), `invaders.py`, `curves.py`, `eval_groups.py`, `final_report.py`, `report_figures.py`, `attribution.py` |

`dycon4/config/defaults.yaml` has comments that say "v4.2 (2026-11-26)" (lines 9 and 12-14). That "v4.2" is an older
internal revision of v4 (job exploration and `L_job`), about two and a half weeks before the `dycon42` package
(2026-12-13, `dycon42/config/v42.yaml:1`); it is not DyCon v4.2.

#### B.3.5 `dycon42/`: DyCon v4.2 and its ablation arms

| Role | Files |
|---|---|
| Method | `explicit.py` (`V42Agent`, v4's jobs and decoding on the claim tables), `agent.py` (`V42LatentAgent.forward_step` `agent.py:181`, learned response `respond` `agent.py:361`, losses `v42_losses` `agent.py:382`), `belief.py` (claim encoding `belief.py:24`, max fusion with `p·γ^age` `belief.py:39`), `lmerge.py` (learned map merge, arm `lmerge`), `v5_agent.py`, `jobs.py` (copied from the archived v5) |
| Install | `install.py` (sections, factory, intent labels for `L_int`, the v4.2 losses, strategy matrix, float16 replay windows `install.py:17-18`) |
| Analyses | `paired.py` (paired t-test on the same seeds, decision `NOT_WORSE`/`WORSE`), `homogeneity.py` (same-target pairs), `viz.py` (claim-table strategy matrix) |
| Configs | `config/v42.yaml` (reference), `config/defaults.yaml` (the `v42:` switches), arms `config/v42_{obs02,noCons,lmerge,K5,noGRU,noMapMem,noMem,noPred,flatCert,noCtxQ,vdn}.yaml`, coefficient arms `config/arms/v42_{job,pred,int}{0,2,3}.yaml` |
| Tests | `tests/test_v42.py`, `test_v42_arms.py`, `test_v42_ablations.py`, `test_v42_paths.py` |

**Two arms named after maps (changed 2026-12-18).** `noMap` is the campaign arm of the user, **no map sharing**:
`v4.share_map: false`, claims still exchanged (the live tree's `dycon42/config/v42_noMap.yaml:1-4`; it trains now,
`tr_A_v42_noMap`). That file is in the live tree only (`git status` of the live tree: untracked); it reaches this branch
with the campaign commit. This branch's no-map-**memory** arm (map lifetimes 0) was renamed `noMapMem`
(`dycon42/config/v42_noMapMem.yaml:1`, `ttl_resource/ttl_invader/ttl_absent: 0` at lines 7-9), because both arms would
otherwise have had the same tag, folder, log and paired-file name (`docs/ABLATION_PLAN_LEARNING_LAYERS.md` §5.1).

#### B.3.6 `dycon43/`: DyCon v4.3

| File | Content |
|---|---|
| `consensus.py` | the rule: `order_keys` (`consensus.py:40-43`) returns the key `(-age, p, claimant priority, claimant index, job)`, most significant first, **freshness first** (user decision 2026-12-18); `fuse` (`:46`) takes the max under it; `reach` (`:66`) and `comm_stats` (`:77`) count disagreements and components wider than K; the theorem and its assumptions are in the docstring (`:24-33`) |
| `agent.py` | `V43Agent(V42Agent)`: deletes `Delta_self` (`:37`), runs round 0 as v4.2 and rounds 1-K with `cons43.fuse` (`:115`); refuses `fixed_rounds: false` (`:191`) |
| `config/v43.yaml`, `config/defaults.yaml` | the v4.2 config plus `v43.enabled: true`; the comment at `v43.yaml:5-8` says why freshness comes first and that `v42.gamma_age` acts only in round 0 |
| `install.py`, entry modules, `tests/test_v43.py`, `README.md`, `CHANGELOG.md` | as for v4.2 |

Why the order changed: with the first key `(p·γ^age, ...)` a teammate relaying an agent's own one-step-old claim with
p = 1 (an explored job) scored 0.9 and beat the agent's fresh proposal whenever its p was below 0.9
(`dycon43/consensus.py:17-20`, `dycon43/README.md`, "Why freshness first"). Details in Part 4.6.

#### B.3.7 `archive/`: code that is kept but not run

- `archive/v5/dycon5/`: DyCon v5 (EB / FL), "frozen, not importable from the project root, not tested"
  (`archive/v5/dycon5/README.md:1`). Next to it the v4.2-latent files moved out of `dycon42/`: `v42_latent.yaml`,
  `test_v42_latent.py`, `chain_v42_latent.sh` (`git status`: renames from `dycon42/config/`, `dycon42/tests/`,
  `dycon42/scripts/`). `dycon42/config/defaults.yaml:10-11` refuses `jobs: latent` for this reason.
- `archive/mag/MAGNET_IMPLEMENTATION.md`: the Mag1-3 design record (moved from `docs/`). The packages `dycon_mag1/`,
  `dycon_mag2/`, `dycon_mag3/` are deleted on this branch (`git status`: `D`). Umbra's record stays in
  `docs/UMBRA_IMPLEMENTATION.md` (Research log §20).
- The live tree still has `dycon5/` and `dycon_mag1-3/` folders; the dry run notes them as "kept ... (the git merge has
  not removed it)" (dry run, "## Notes"). After the merge only `__pycache__` should remain, which `--apply` then deletes
  (`reorganize_20261217.py:246-252`).

#### B.3.8 `scripts/`

| Group | Scripts | Notes |
|---|---|---|
| Train, evaluate | `dycon_train.sh`, `dycon_train_old.sh` (`--legacy`), `dycon_train_OPM.sh`, `final_eval.sh`, `periodic_eval.sh`, `aggregate_final_eval.sh`, `evaluate.sh`, `train.sh`, `summarize.sh`, `plot.sh` | the last four drive the `support/` toolkit |
| Chains (unattended) | `chain_arm.sh` (one 6-seed arm: lock, train, S5 evaluation, tier lists), `chain_20261217.sh` (campaign 2026-12-17), `chain_ablations_20261217.sh` (v4.3 + 7 v4.2 learning-layer arms) | `chain_arm.sh:26` exports `DYCON_RESULTS_ROOT` = the arm's data folder |
| After the campaign | `after_campaign_20261217.sh` (host waiter: commit → merge → `--apply` → tests → ablation chain), `host_commit_20261217.sh` | see Part 6.15 |
| Progress | `progress_ablations_20261217.py` (one line at 07:00 / 13:00 / 00:00); the campaign's `progress_20261217.py` is in the live tree only | |
| Dashboards, renders | `dashboard.sh`, `dycon_dashboard.sh`, `eval_dashboard.sh`, `dycon_tensorboard.sh`, `tensorboard.sh`, `dycon_render.sh`, `dycon_render_perception.sh`, `policy_gif.sh` | `dycon_tensorboard.sh:7` and `policy_gif.sh` find runs with `find_run` |
| Diagnostics | `diagnose_plan.sh`, `plan_ratios.sh` | v2 plan losses |
| Host safety | `host_ram_guard.sh` | kills every chain and python3 process above `LIMIT_GB=55` (`host_ram_guard.sh:14`) |
| Release, deployment | `prepare_release.py`, `export_policy.py` (ONNX / TorchScript for `ros2_go2/`) | |
| One-off | `oneoff/reorganize_20261217.py` + its dry run, `oneoff/rename_v6_to_v42.py` | |

Deleted on this branch (`git status`: `D`), because their campaigns are over and their logs are kept in the results:
`chain_20261214.sh`, `chain_final.sh`, `chain_v2.sh`, `host_final_commit.sh`, `host_v42_latent_commit.sh`,
`queue_20261215.sh`, `ram_probe.sh`, and the per-campaign chains in `dycon4/scripts/` (`chain_v4.sh`, `chain_v4abl.sh`,
`chain_fair.sh`, `chain_mem.sh`, `chain_obs.sh`, `chain_seeds12.sh`, `chain_noplanq.sh`, `chain_auxq.sh`,
`chain_evals.sh`, `figure_evals.sh`) and `dycon42/scripts/` (`chain_v42_12.sh`, `chain_v42_K6.sh`, `chain_v42_obs02.sh`).
The RAM probe's own copy (`rss_probe.sh`) stays with its results in `results/2026-12-14_ram/data/` (was
`r_evals/ram_20261214/`).

#### B.3.9 Tests

- `tests/`: the shared tests (environment, consensus, learner, evaluation, dashboards, leak test, release) and
  `tests/test_results_layout.py` (order of `find_run`, `results_root`, `moved`; no torch needed, `:1`).
- `dycon4/tests/`, `dycon42/tests/`, `dycon43/tests/`: per version.
- How they run: in the container, on CPU, with `unittest` (there is no pytest there). `after_campaign_20261217.sh`
  step 4 runs `python3 -B -m unittest discover -s tests`, `-s dycon42/tests -t .` and `-s dycon43/tests -t .` with
  `CUDA_VISIBLE_DEVICES=` (`after_campaign_20261217.sh:102-106`). `dycon4/tests/` is not in that list.
- `archive/v5/` tests are not run (archived).

#### B.3.10 `docs/`

| File | Content |
|---|---|
| `TECHNICAL_REPORT.md` | this report; the old text is Appendix A (Research log) |
| `ALGORITHMS.md` | component cards of COPA, A-QMIX, A-QMIX-full, DyCon v2, v4, v4.2 (mode A) |
| `ABLATION_PLAN_LEARNING_LAYERS.md` | the plan of the v4.2 learning-layer ablations and v4.3 (2026-12-18; §4 the chain, §5.1 the `noMap` / `noMapMem` clash, §6 ETA) |
| `DYCON42_FEASIBILITY.md` | v4.2 design |
| `UMBRA_IMPLEMENTATION.md` | Umbra record (failed, deleted) |
| `V2_STATUS.md` | v2 results and the version history |
| `COMMANDS.md`, `CHANGELOG.md` | commands; changes (frozen items listed at its top) |
| `eval_metrics.md`, `agent_perception.md`, `validation.md`, `diagnosis_*.md` | metrics, what an agent perceives, validation, v2 diagnostics |
| `figures/` | workflow diagrams (`make_workflows.py`), perception and strategy-matrix pictures |
| `release_review.txt`, `release_verification.json`, `runtime_environment.json`, `legacy-README.md` | release records |

---

### B.4 Topic → file (the Research log's file map, brought up to date)

| Topic | v4 | v4.2 | v4.3 | Shared / base |
|---|---|---|---|---|
| Environment, reward | | | | `copa/environment/mpe84.py`, `dycon/env/dynamic_env.py`, `dycon/env/scenario.py` |
| Radio | | | | `dycon/comm.py` |
| Mode B sensing | | | | `dycon/env/sensing.py`, `docs/agent_perception.md` |
| Map, jobs, decoding | `dycon4/tasks.py` | reused (+ `dycon42/lmerge.py` in arm `lmerge`) | reused | |
| Agent | `dycon4/agent.py` | `dycon42/explicit.py`, `dycon42/agent.py` | `dycon43/agent.py` | v2: `dycon/modules/agent.py` |
| Consensus | `dycon4/consensus.py` | `dycon42/belief.py` + `respond` (`dycon42/agent.py:361`) | `dycon43/consensus.py` | bookkeeping: `dycon/modules/consensus.py` |
| Losses | `dycon/modules/losses.py`, `dycon/learner.py` + `L_job` in `dycon4/agent.py:173` | `dycon42/agent.py:382` (`v42_losses`), added by `dycon42/install.py` | as v4.2 | TD: `dycon/learner.py` |
| Config | `dycon4/config/v4.yaml`, `defaults.yaml` | `dycon42/config/v42.yaml`, `defaults.yaml` | `dycon43/config/v43.yaml`, `defaults.yaml` | `dycon/config/dycon.yaml`, `dycon/config.py` |
| Paired test, homogeneity | | `dycon42/paired.py`, `dycon42/homogeneity.py` | same | |
| Tier lists, outliers | `dycon4/compare.py`, `outliers.py`, `config/excluded_seeds.yaml` | same | same | |
| Baselines | `dycon4/aqmix_comm.py` (fair) | | | `copa/modules/*`, `dycon/baselines.py` |
| RAM guard | | | | `scripts/host_ram_guard.sh` (55 GiB); probe records in `results/2026-12-14_ram/data/` (was `r_evals/ram_20261214/`) |
| Results layout | | | | `dycon/paths.py`, `results/README.md`, `scripts/oneoff/reorganize_20261217.py` |

Rows of the old map that changed place: `dycon42/config/v42_latent.yaml` → `archive/v5/v42_latent.yaml`; "Magnet2
(standby) `dycon_mag2/`" → deleted, record `archive/mag/MAGNET_IMPLEMENTATION.md`, field analysis
`archive/mag/{data,media}/mag2_field_20261214/` (was `r_evals/mag2_field_20261214/`); `scripts/ram_probe.sh` → deleted
(see B.3.8).

---

### B.5 The results layout

#### B.5.1 Why it changed

Before the move the results lived in eight roots (`reorganize_20261217.py:41-42`): `results/` (pre-v4 runs and copies of
baseline runs), `results_v4/`, `results_v42/`, `results_v5/`, `results_mag1/`, `results_mag2/`, `results_mag3/` and
`r_evals/` (analyses). A run's folder said which *code version* made it, not what the run was *for*, so the reference
run of v4.2, its ablation arms, an archived latent variant and an aborted run sat side by side in `results_v42/`, and
the tables that compare them were loose files next to them. The new layout sorts by purpose (user 2026-12-17,
`dycon/paths.py:23`, `results/README.md`, "The three roots"):

| Root | What goes there |
|---|---|
| `results/<YYYY-MM-DD>_<label>/` | a campaign or an analysis of that day: the 12-seed runs (`+` tags), their tables, evaluations, reports |
| `ablations/<method>/<ablation>/` | one ablation arm; `<method>` ∈ `v4`, `v4.2`, `v4.3`, `A-QMIX`, `COPA`; `_reference` = the base run of the method (6 seeds for v4.2, 5 for v4), `_tables` = tables shared by several arms |
| `archive/{v5,mag,pre-v4}/` | archived methods and records |

#### B.5.2 `media/` and `data/`

Every date, ablation and archive folder has two parts (`reorganize_20261217.py:12-13`): `media/` holds what one looks
at (`.png .gif .jpg .jpeg .svg .html .mp4 .pdf`, `reorganize_20261217.py:53`), `data/` everything else (run folders,
tables, JSON, CSV, logs, the analysis scripts). **A run folder is moved whole into `data/<TAG>/`, GIFs included**,
because the code reads its inner structure (`<TAG>/<method>/seed<S>/`, `evals/`, `dashboard/`); only loose files,
exports and the former `r_evals/` analyses are split between `media/` and `data/` (`reorganize_20261217.py:226-235`,
`Plan.split`). The script only moves files (`shutil.move`, `reorganize_20261217.py:374-401`); **no file content is
edited**, so paths written inside old logs, tables and READMEs still name the old places (use `moved`, B.9).

#### B.5.3 Inside a run folder (unchanged by the move)

Example `tr_A_v42` (listed in the live tree, `results_v42/tr_A_v42/`):

```
<TAG>/
├── launch.json, run_meta.json, logs/<method>-seed<S>.log
├── evals/<SET>_best_<timestamp>.json            launch-level summary of a final evaluation
├── dashboard/<method>_seed<S>/ ...              GIFs (best_policy.gif on S5 #0, dycon.yaml:348-349), final_eval_*.png
└── <method>/seed<S>/                            <method> = dycon (every DyCon version), aqmix, copa, ...
    ├── effective_config.yaml, assumptions.txt, run_meta.json, progress.json, completed.json
    ├── best_val/ (agent.th, mixer.th, opt.th, ...), best_val.json, val_history.csv
    ├── evals/<SET>_best_<timestamp>/{eval.json, episodes.csv, eval.log, final_eval_*.png|pdf}
    ├── checkpoints/step_<N>/, tensorboard/, live/, metrics.csv     heavy: not committed (B.5.6)
    └── strategy/step_<N>.npz                    claim tables per checkpoint (v4.2/v4.3, strategy_matrix: true)
```

**Tags.** `tr_...` is a test run (6 seeds in the recent arms), `+...` a confirmed run (12 seeds), allowed by
`dycon/config.py:419-428` (user 2026-12-02: "+" marks a confirmed run). `tr_A_...` is mode A, `tr_Bego_...` mode B with
ego features. Tags are **kept** by the move; only the folders above them change. That is why one function, `find_run`,
is enough to keep every tool working (B.9), and why `dycon4/config/excluded_seeds.yaml` (keyed by tag) needs no edit.

#### B.5.4 The placement rules (for files the dry run does not list)

In order of precedence (`reorganize_20261217.py:261-312`, `place`):
1. Listed for deletion (`:45-46`): `results_v4/tr_A_v4_fail`, `results_v4/tr_A_v4_eps0_oom`,
   `results_v42/_aborted_tr_A_v42_K6_20261214`, `results_v42/probe_lmerge`, `r_evals/failed_20261217`.
2. `.train.lock` files are deleted; the shared lock is `results/.train.lock` from now on (`:267-270`; `chain_arm.sh:25`).
   Other dot files go to `archive/markers/<old root>/`.
3. `results_mag1-3/`: only the records (`*compare*.txt`, `*paired*.txt`, `*outliers*.txt`, `chain_*.log`, `:54`) go to
   `archive/mag/data/`; runs and probes are deleted.
4. `r_evals/<name>_<YYYYMMDD>/` → `results/<YYYY-MM-DD>_<name>/{media,data}/`, except `mag*` and `field_reality_*`
   (→ `archive/mag/`) and `v5fl_*`, `v42_latent_*` (→ `archive/v5/`) (`:79-81`, `:328-341`).
5. Loose files of `results_v4/` and `results_v42/` by name pattern (`:60-78`); a loose `v42_<arm>_compare_S5.txt`,
   `_outliers.txt`, `_paired.txt` or `chain_v42_<arm>.log` → `ablations/v4.2/<arm>/data/` (`:76`).
6. Everything in `results_v5/` and `tr_A_v42_latent` → `archive/v5/data/` (`:290-291`).
7. `results/<tag>` copies of `results_v4` runs: deleted when every file equals, or is a byte prefix of, the same file in
   `results_v4/<tag>`; `tr_AQF2`'s files that exist only in `results/` (20 dashboard files) join `results_v4/tr_AQF2`
   first; a copy that differs (`tr_COPA2`: 1 changed log) is kept, stripped, in `archive/pre-v4/data/`
   (`:15-17`, `:293-300`; dry run, "## Duplicates" and "## Merged").
8. Pre-v4 runs (`tr_A_old*`, `tr_Bego_old*`, `*_f5Mpsi`, `tr_A2`, `tr_Bego2/3`, `tr_AQF1`, `tr_COPA1`, `tr_AQMIX2`,
   `tr_A_abl_*`, `:50`) → `archive/pre-v4/data/`, stripped of the heavy parts (`:301-302`).
9. `+v4A_noCons` → `ablations/v4/noCons_12seeds/data/` (`:304-305`): a 12-seed run that is an ablation.
10. Other `+` runs → `results/<date of their last S5 final evaluation>_<label>/data/`, label `v42-seeds12` (`+v42...`),
    `seeds12-modeB` (`+v4B...`) or `seeds12` (`:55`, `:129-132`, `:306-308`). Later S3 / S4 / invader re-evaluations do
    not move the date (`:14`).
11. `tr_*` runs → `ablations/<method>/<arm>/data/` by `ablation(tag)` (`:135-148`): `tr_A_v<d><d?>_<arm>` → method
    `v<d>.<d>` or `v<d>`, arm `<arm>` (no arm = `_reference`); `tr_Bego_v4_<x>` → `v4/modeB_<x>`; `tr_AQ*` → `A-QMIX`;
    `tr_COPA*` → `COPA`.
12. Anything else is **unclassified**, and `--apply` then refuses to run (`:344-347`), as it refuses while a training
    lock is held, a training process is alive, or a destination exists (`:22-23`, `:344-357`). The dry run of 01:26
    lists exactly those reasons ("## --apply would refuse now": the lock and the running `tr_A_v42_lmerge` training).

#### B.5.5 What the move deletes

463 deletions, 131.9 GB (dry run, "## Deletions"): 433 heavy parts of archived runs (checkpoints, TensorBoard logs,
live snapshots, `metrics.csv`, optimizer states of pre-v4 runs), 10 `__pycache__` folders, the 5 user-listed items of
rule 1, the duplicate `results/` copies of rule 7 (`+AQMIX_std` 9.6 GB, `+COPA_std` 7.5 GB, `tr_AQMIX1` 8.1 GB, `tr_AQF2`
4.1 GB, `tr_AQMIX_obs02` 2.4 GB, `tr_COPA_obs02` 1.9 GB), the Mag runs and probes of rule 3 (among them
`results_mag1/+mag1A` 15.0 GB, `tr_A_mag1` 7.5 GB, `results_mag3/tr_A_mag3` 3.4 GB, `results_mag2/tr_A_mag2` 2.5 GB), and
the old lock `results_v4/.train.lock`. Every deletion is a line `old<TAB>DELETED<TAB>bytes` in `archive/MOVES.tsv`
(`reorganize_20261217.py:384-388`).

#### B.5.6 What git keeps

The results are committed as `results_v4/` was (user 2026-12-04: results and best policies), except the heavy parts:
`checkpoints/`, `tensorboard/`, `live/`, `metrics.csv`, `events.jsonl` and the optimizer states `best_val/*opt.th`
(`.gitignore:1-16`, `:25-30`). `archive/pre-v4/` keeps only `.json .yaml .csv .txt .log` (`.gitignore:17-24`). One
exception: the best `+v4A_std` seed (1005) stays whole, checkpoints included (`.gitignore:31-33`, commit `0be73ba`).
The dry run's estimate (its "## Git estimate"): 192,226 files (322.3 GB) after the move, of which git would add 15,573
files (3.9 GB): `results/` 5,776 files 1.9 GB, `ablations/` 7,056 files 1.6 GB, `archive/` 2,741 files 343.3 MB; no
file of 95 MB or more (GitHub refuses files above 100 MB, `reorganize_20261217.py:57`).

#### B.5.7 `_review/`

A `_review/` folder is **not** part of this layout: the reorganization script, its dry run, `dycon/paths.py`,
`results/README.md` and `.gitignore` do not mention it, and no `_review*` folder exists in the live tree or in this
worktree (search of 2026-12-18). The script has no "to be reviewed" category by design: an item it cannot place stops
`--apply` (B.5.4, rule 12), and a duplicate that differs is archived, not parked. If a review folder is wanted, it has
to be added to `RUN_GLOBS` (`dycon/paths.py:23`) only if runs are put there, otherwise `find_run` will not see them.

---

### B.6 Dated result folders (from the dry run)

Sizes are "on disk / git would add" (dry run, "## Destination folders"). Sorted by date.

| Folder | Content | Old path(s) | Size |
|---|---|---|---|
| `results/2026-12-01_important_runs/` | training curves of the user's key runs (`media/curves_seeds.png`, `curves_mean.png`; `data/curves.csv`) | `results_v4/exports/important_runs_20261201/` | 787.4 KB / 787.4 KB |
| `results/2026-12-03_evals/` | the evaluation batch of 2026-12-03: `1_standard_S3`, `_S4`, `_S5`, `2a_dycon_ablations_S5`, `2b_v4_vs_aqmix_comm_S5`, `3_obs_ablation_S5`, `4_obs02_vs_baselines_S5_inv3`, + `chain_evals.log` | `r_evals/evals_20261203/`, `results_v4/chain_evals.log` | 6.6 MB / 6.1 MB |
| `results/2026-12-04_figures/` | method box plots on S3, S4, S5, S5_inv2, S5_inv3, the task table, + `figure_evals.log` | `r_evals/figures_20261204/`, `results_v4/figure_evals.log` | 1.5 MB / 1.5 MB |
| `results/2026-12-04_seeds12/` | `+v4A_std` (v4, 12 seeds; dated by its last S5 evaluation, B.5.4 rule 10, so apart from the other 12-seed runs) | `results_v4/+v4A_std` | 14.7 GB / 1.2 GB |
| `results/2026-12-06_seeds12/` | `+AQMIX_std`, `+AQMIX_memComm`, `+COPA_std`, `+v4A_obs02`; `seeds12_compare_S5.txt`, `seeds12_outliers.txt`, `chain_seeds12.log`; the 12-seed figures `12seeds_S5/` (split into `media/` and `data/`) | `results_v4/+...`, `results_v4/seeds12_*`, `r_evals/seeds12/12seeds_S5/` | 43.2 GB / 376.3 MB |
| `results/2026-12-08_seeds12-modeB/` | `+v4B_std` (v4 mode B, 12 seeds) | `results_v4/+v4B_std` | 14.7 GB / 97.7 MB |
| `results/2026-12-10_plan_homogeneity/` | `homogeneity.py`, `.json`, `_summary.txt` (same-target pairs, v4 and v5) | `r_evals/plan_homogeneity_20261210/` | 13.3 KB |
| `results/2026-12-10_plan_knockout/` | test-time plan knockouts of `v4_std` and `v5_FL` (scripts, logs, summary) | `r_evals/plan_knockout_20261210/` | 179.3 MB / 13.4 MB |
| `results/2026-12-10_strategy_matrix/` | strategy matrices and GIFs of v4 std seed 1005, v4 obs02 seed 1011, v5 FL seed 1003, with the recordings | `r_evals/strategy_matrix_20261210/` | 3.3 MB |
| `results/2026-12-13_final_compare/` | `FINDINGS.txt`, `README.txt`, `multi_invaders/`, `team_size_S3_S4_S5/`, `v4_vs_baselines_12seeds/`, all-variants box plots, v4/v5/Mag1/Umbra1 table, workflow pictures, `chain_final.log`, `final_commit.log` | `r_evals/final_compare_20261213/`, `results_v4/chain_final.log`, `results_v4/final_commit.log` | 7.1 MB |
| `results/2026-12-14_ram/` | RAM probes of v4.2, v4.2-K6, v4.2-latent, Mag2; `guard.log` of the host RAM guard; `rss_probe.sh`, `views.py`, `window_size.py` | `r_evals/ram_20261214/` | 107.5 KB / 8.4 KB |
| `results/2026-12-16_v42-seeds12/` | `+v42A` (v4.2, 12 seeds); `v42_12_compare_S5.txt`, `v42_12_outliers.txt`, `v42_12_vs_v4_paired.txt`, `chain_v42_12.log` | `results_v42/+v42A`, `results_v42/v42_12_*`, `results_v42/chain_v42_12.log` | 14.0 GB / 166.3 MB |
| `results/2026-12-16_v42_report/` | the v4.2 report set: box plot vs baselines, task table, training curves, all runs ranked, top-10 trimmed, best-seed GIFs of COPA, A-QMIX, v4.2, v4 | `r_evals/v42_report_20261216/` | 23.7 MB |
| `results/README.md` | the layout README | `r_evals/README.md` is archived as `archive/markers/r_evals/README.md` because the new README exists (`reorganize_20261217.py:333-334`) | |

Two more files are written to `results/` directly, not in a date folder: `results/.train.lock` (the shared training
lock, `chain_arm.sh:25`) and the logs and summary of the ablation chain, which spans several folders
(`results/2026-12-23_ablation-chain/data/chain_ablations_20261217.log`, `results/2026-12-23_ablation-chain/data/ablations_20261217_summary.txt`; `chain_ablations_20261217.sh:12-14`).
`results/2026-12-23_ablation-chain/data/after_campaign_20261217.log` holds the waiter's log after the move (`after_campaign_20261217.sh:15-16`).

**New dated folders.** A run started without `$DYCON_RESULTS_ROOT` goes to `results/<today>_<label>/data/<TAG>/`
(`dycon/paths.py:51-58`); the final-evaluation dashboard's Save writes `results/<today>_<name>/media/` and refuses an
existing name (`results/README.md`, "How the dashboards and reports save"); `dycon4.final_report` and
`dycon4.report_figures` write to `results/<today>_final_compare/media/` and `results/<today>_figures/media/` unless
`--out` is given (`dycon/paths.py:100-102`).

---

### B.7 Ablation folders

#### B.7.1 From the dry run (41 folders)

Each folder holds `data/<TAG>/` and, where they exist, the arm's `*_compare_S5.txt`, `*_outliers.txt`,
`*_paired.txt` and `chain_*.log`. Results and their reading: Part 6.

| Method | Folder | Run (old path) | What the arm changes | Size |
|---|---|---|---|---|
| v4 | `_reference` | `tr_A_v4` + the export `eval_20261127_225045/` (`results_v4/`) | the v4 base run (5 seeds, 1001-1009; Part 6.1) | 6.3 GB / 68.6 MB |
| v4 | `_tables` | 14 shared tables and chain logs: `compare_S5.txt`, `consensus_vs_comm_S5.txt`, `invaders_S5.txt`, `mem_compare_S5.txt`, `obs_compare_S5.txt`, `obs_invaders_S5.txt`, `robustness_S5.txt`, `v4abl_compare_S5.txt`, `v4abl_outliers.txt`, `chain_v4.log`, `chain_v4_fail.log`, `chain_v4abl.log`, `chain_mem.log`, `chain_obs.log` (`results_v4/`) | | 17.0 MB / 25.8 KB |
| v4 | `K0` | `tr_A_v4_K0` | K = 0: no rounds, hence no messages and no map merge (Part 6.2; `--K 0` in the run's `launch.json`) | 6.0 GB |
| v4 | `eps0` | `tr_A_v4_eps0` | no agreement: no averaging of the plan copies (ε = 0) and L_acc off; messages, ψ, map merge stay (`dycon4/config/v4_eps0.yaml:1-4`) | 6.1 GB |
| v4 | `noCons_12seeds` | `+v4A_noCons` | eps0 on 12 seeds (its `launch.json` runs `dycon4/config/v4_eps0.yaml`) | 14.7 GB / 91.3 MB |
| v4 | `c4`, `cevent` | `tr_A_v4_c4`, `tr_A_v4_cevent` | consensus every 4 steps / only on events (`v4_c4.yaml:1-2`, `v4_cevent.yaml:1-2`) | 7.3 GB each |
| v4 | `gru5`, `mapS`, `gru5_mapS` | `tr_A_v4_gru5`, `_mapS`, `_gru5_mapS` | GRU reset every 5 steps; map lifetimes 10 / 15 / 5; both (`v4_gru5.yaml`, `v4_mapshort.yaml`, `v4_gru5_mapshort.yaml`) | 3.7 GB each |
| v4 | `gru73`, `gru37` | `tr_A_v4_gru73`, `_gru37` | deployment memory: GRU zeroed every 73 / 37 steps | 7.3 GB each |
| v4 | `frz5` | `tr_A_v4_frz5` | schedules frozen at 5 M steps | 3.7 GB |
| v4 | `noplanQ`, `auxQ` | `tr_A_v4_noplanQ`, `tr_A_v4_auxQ` (+ their tables and chain logs) | no plan → action path; + an auxiliary plan-aware critic | 7.2 GB; 10.7 GB |
| v4 | `obs02`, `obs05`, `obsinf` | `tr_A_v4_obs02`, `_obs05`, `_obsinf` | observation radius 0.2 L, 0.5 L, unlimited | 3.7 GB each |
| v4 | `modeB` | `tr_Bego_v4` | mode B (cone, ego features) | 6.3 GB |
| v4 | `modeB_c30`, `_c60`, `_c90`, `_c120r2`, `_c120r325`, `_frz5` | `tr_Bego_v4_<x>` | cone aperture 30° / 60° / 90°; 120° with 2.0 m / 3.25 m range (Part 6.7); frozen schedules in mode B | 3.7 GB each |
| v4.2 | `_reference` | `tr_A_v42`, `v42_compare_S5.txt`, `v42_outliers.txt`, `v42_vs_v4_paired.txt`, `chain_v42.log`, `chain_20261214.log` (`results_v42/`, `results_v4/`), the best-policy GIF (`r_evals/v42_best_policy_seed1009_S5-0.gif`) | the 6-seed v4.2 base run | 7.0 GB / 69.3 MB |
| v4.2 | `_tables` | `chain_20261217.log`, `chain_v42_K6.log`, `v42_homogeneity.{json,log,txt}` (`results_v42/`) | | 198.4 KB |
| v4.2 | `noCons` | `tr_A_v42_noCons` + tables, paired file, log | no claim exchange (`v42_noCons.yaml:14`) | 7.0 GB / 64.9 MB |
| v4.2 | `lmerge` | `tr_A_v42_lmerge`, `chain_v42_lmerge.log` | learned map merge (`v42_lmerge.yaml:14`) | 2.4 GB (training at 01:26) |
| v4.2 | `obs02` | `tr_A_v42_obs02` + tables, paired file, log, two early-evaluation logs (`r_evals/v42_obs02_early_eval_100{1,3}.log`) | radius 0.2 L (`v42_obs02.yaml:32`) | 7.0 GB / 67.8 MB |
| A-QMIX | `AQMIX1`, `AQF2` | `tr_AQMIX1`, `tr_AQF2` (`results_v4/`) | stock A-QMIX; stock A-QMIX-full | 8.1 GB; 4.1 GB |
| A-QMIX | `AQ_gru`, `AQ_mem`, `AQ_comm`, `AQF_mem`, `AQF_comm` | `tr_AQ_gru`, ... | fair baselines: carried GRU; + own map; + v4's radio; the same on A-QMIX-full (`dycon4/config/aq*.yaml:1`) | 4.7-4.8 GB each |
| A-QMIX | `AQMIX_obs02` | `tr_AQMIX_obs02` | radius 0.2 L | 2.4 GB |
| A-QMIX | `_tables` | `fair_compare_S5.txt`, `fair_robustness_S5.txt`, `chain_fair.log` | | 5.1 MB |
| COPA | `COPA2`, `COPA_obs02` | `tr_COPA2`, `tr_COPA_obs02` (`results_v4/`) | stock COPA; radius 0.2 L | 3.2 GB; 1.9 GB |

#### B.7.2 Arms trained after the dry run (by rule)

These folders do not exist in the dry run; their place follows from rules 5 and 11 of B.5.4 and, for the chain, from
`chain_ablations_20261217.sh:58` and `:64` (which write there directly through `$DYCON_RESULTS_ROOT`).

| Folder | Tag | Config | Source of the run |
|---|---|---|---|
| `ablations/v4.2/lmerge/` (rest) | `v42_lmerge_compare_S5.txt`, `_outliers.txt`, `_paired.txt` | | written after 01:26 (present in the live `results_v42/`) |
| `ablations/v4.2/noMap/` | `tr_A_v42_noMap` | live tree `dycon42/config/v42_noMap.yaml` (`share_map: false`) | campaign 2026-12-17, training now (status 15:03); done 18:59 JST, −12.6 paired (p = 0.077), §6.10 |
| `ablations/v4.2/K5/` | `tr_A_v42_K5` | `dycon42/config/v42_K5.yaml` (K = 5) | campaign, queued (status 15:03); training since 19:00 JST |
| `ablations/v4.2/{job,pred,int}{0,2,3}/` | `tr_A_v42_job0` ... `tr_A_v42_int3` | `dycon42/config/arms/v42_*.yaml` | campaign, queued |
| `ablations/v4.3/_reference/` | `tr_A_v43` | `dycon43/config/v43.yaml` | ablation chain, arm 1 |
| `ablations/v4.2/{noGRU,noMapMem,noMem,noPred,flatCert,noCtxQ,vdn}/` | `tr_A_v42_<arm>` | `dycon42/config/v42_<arm>.yaml` | ablation chain, arms 2-8 (`chain_ablations_20261217.sh:22`) |

The campaign also writes `results_v42/commit_20261217.log`, `campaign_*` files and the done marker; by rule 5 the first
two go to `ablations/v4.2/_tables/data/` (`reorganize_20261217.py:73-74`) and the marker to
`archive/markers/results_v42/`. Mag3's stage-1 run `results_mag3/tr_A_mag3` is deleted and its records kept
(rule 3).

---

### B.8 `archive/` after the move

| Folder | Content | Old path(s) | Size |
|---|---|---|---|
| `archive/v5/` | `tr_A_v5_eb`, `tr_A_v5_fl`, `+v5A_fl`, the v5 chain logs and tables (`v5_compare_S5.txt`, `v5fl12_compare_S5.txt`, `v5fl_generalisation_table.txt`, ...); `tr_A_v42_latent` with its compare, homogeneity, gate and commit files; the analyses `v5fl_generalisation_20261212/`, `v5fl_plan_vs_behaviour_20261214/`, `v42_latent_decoder_20261213/`; plus the code of B.3.7 | `results_v5/`, `results_v42/` (latent files), `r_evals/v5fl_*`, `r_evals/v42_latent_*` | 33.1 GB / 261.3 MB |
| `archive/mag/` | the Mag1-3 records (`mag1_compare_S5.txt`, `mag1_12_compare_S5.txt`, `mag1_outliers.txt`, `mag2_compare_S5.txt`, `mag3_compare_S5.txt`, chain logs) and the field analyses `mag1_field_20261214/`, `mag1_plan_20261214/`, `mag2_field_20261214/`, `mag3_field_20261217/`, `field_reality_20261214/`; plus `MAGNET_IMPLEMENTATION.md` | `results_mag1-3/`, `r_evals/mag*`, `r_evals/field_reality_20261214/` | 4.9 MB / 1.2 MB |
| `archive/pre-v4/` | pre-v4 runs stripped of heavy parts (`tr_A_old1`, `tr_A_old2_OPM`, `tr_A_old_f5M`, `tr_A_f5Mpsi`, `tr_A2`, `tr_A_abl_K0`, `tr_A_abl_noplan`, `tr_A_abl_noread`, `tr_Bego_old`, `tr_Bego_old2_OPM`, `tr_Bego_f5Mpsi`, `tr_Bego2`, `tr_Bego3`, `tr_AQF1`, `tr_AQMIX2`, `tr_COPA1`, the differing copy `tr_COPA2`), `aggregate_final_eval_S5_best.{csv,json}`, `ablation_study.log`, `chain_v2.log`, the export `eval_20261123_205634/` | `results/` | 1.1 GB / 80.7 MB |
| `archive/markers/` | `results/.eval_dashboard.json`, `results_v4/.final_ready`, `.repro12_ok_copa`, `.repro12_ok_v4`, `results_v42/.v42_latent_ready`; `r_evals/README.md` | the old roots | 136 B |
| `archive/MOVES.tsv` | one line per moved, merged or deleted item, `old<TAB>new|DELETED<TAB>bytes`, header `old new bytes`, written and flushed line by line during `--apply` (`reorganize_20261217.py:380-394`) | | |
| `archive/.reorg_20261217_done` | written last, so a crash leaves no done marker; `after_campaign_20261217.sh` skips steps 1-3 when it exists (`reorganize_20261217.py:400`; `after_campaign_20261217.sh:14`) | | |

---

### B.9 How to find a run or an old path

**A run by tag: `dycon.paths.find_run(tag)`** (`dycon/paths.py:66-72`). It returns the first existing
`<data>/<tag>` over `run_roots()` (`:61-63`), i.e. over `results/*/data`, then `ablations/*/*/data`, then
`archive/*/data` (`RUN_GLOBS`, `:23`), each group sorted, or `None`. Because the dates are ISO, "sorted" means the
**oldest** date folder wins if a tag were in two of them. `dycon4.compare` (`compare.py:26`), `dycon4.final_report`,
`dycon4.curves`, `dycon4.eval_groups`, `dycon4.report_figures`, `dycon42.homogeneity` (`homogeneity.py:108`),
`dycon.final_eval` (for a tag not in the current results root, `final_eval.py:80-84`), the training dashboard
(`dashboard.py:157`), `scripts/dycon_tensorboard.sh:7` and `scripts/policy_gif.sh` all use it, so a tag is found wherever
the move put it.

```bash
# shell (chains use this form): prints the data folder holding the tag, relative to the project, else the default
python3 -B -m dycon.paths tr_A_v42 NONE          # after --apply: ablations/v4.2/_reference/data
python3 -B -m dycon.paths +v42A NONE             # after --apply: results/2026-12-16_v42-seeds12/data
```
```python
from dycon import paths
paths.find_run('tr_A_v42')   # Path(.../ablations/v4.2/_reference/data/tr_A_v42), or None
paths.run_roots()            # every data folder, in search order
```

Checked on 2026-12-18: in this worktree, which has no new-layout runs yet, `python3 -B -m dycon.paths tr_A_v42 NONE`
prints `NONE`; on a scratch copy of the new layout `find_run` returned `ablations/v4.2/_reference/data/tr_A_v42` and
`results/2026-12-16_v42-seeds12/data/+v42A`. The default argument is **required** in the shell form when the tag may be
missing: without it the module raises `IndexError` (`dycon/paths.py:105-107` reads `sys.argv[2]`; reproduced).

**An old path: `dycon.paths.moved(old)`** (`dycon/paths.py:75-97`). It reads `archive/MOVES.tsv` and returns every path
that now holds what `old` held: the new place of `old` itself or of a folder above it (with the rest of the path
appended), or, when `old` was split, every folder its files went to. Before the move (no `MOVES.tsv`) it returns
`[ROOT/old]`, so code that uses it works on both layouts; `dycon42/homogeneity.py:36` reads its stored v4 / v5 rows
this way.

```python
from dycon import paths
paths.moved('r_evals/seeds12/12seeds_S5')
#  -> [results/2026-12-06_seeds12/data/12seeds_S5, results/2026-12-06_seeds12/media/12seeds_S5]   (split: both)
paths.moved('results_v42/v42_noCons_paired.txt')
#  -> [ablations/v4.2/noCons/data/v42_noCons_paired.txt]
paths.moved('results_v42/tr_A_v42/dycon/seed1001/best_val')
#  -> [ablations/v4.2/_reference/data/tr_A_v42/dycon/seed1001/best_val]     (a folder above it moved)
```

These three outputs were checked on 2026-12-18 with a scratch `MOVES.tsv` made of the matching lines of the dry run.
By hand: `awk -F'\t' '$1 ~ /^results_v42\/tr_A_v42/' archive/MOVES.tsv`, or, before the move, search the dry run for
`<old path> ->`.

**Where a new run goes: `dycon.paths.results_root(label)`** (`dycon/paths.py:51-58`): `$DYCON_RESULTS_ROOT` (absolute
or relative to the project) if set, else `results/<today>_<label>/data`. `scripts/chain_arm.sh:26` exports its
RESULTS_ROOT argument, so every step of an arm (training, evaluation, tables) uses the arm's folder.

**Pitfalls.**
1. **A tag must be unique across all roots, but only the current root is checked.** `dycon/run_seeds.py:91-92` refuses
   a tag whose folder exists in the results root it writes to; it does not look in the other roots. Two runs with one
   tag in different folders would both exist, and `find_run` would return only the first. This nearly happened with
   `tr_A_v42_noMap` (B.3.5; `docs/ABLATION_PLAN_LEARNING_LAYERS.md` §5.1). Choose a new tag for every launch.
2. **Old paths inside files are not rewritten** (B.5.2). A table that says `results_v42/...` is translated with `moved`.
3. **A run started by hand on another day** goes to a new date folder (`results_root` uses today's date), unless
   `$DYCON_RESULTS_ROOT` is set. That is intended for analyses, not for resuming an arm.
4. **Run folders are not split** into `media/` / `data/`: a run's GIFs stay in `data/<TAG>/dashboard/` (B.5.2).

---

### B.10 Default hyperparameters of v4, v4.2 and v4.3

The Research log's "Appendix A. Default hyperparameters" (2026-12-07) gives the values of the v2-era defaults; this
table gives the values each current method actually runs with. A value in one cell spanning the versions ("all") is
the same in v4, v4.2 and v4.3. Paths without a package are `dycon/config/dycon.yaml`. **Why the sources differ:** a
v4.2 or v4.3 run loads `dycon/config/dycon.yaml`, then the `v4` section (`dycon4/config/defaults.yaml`), the `v5` and
`v42` sections (`dycon42/config/defaults.yaml`), the `v43` section (`dycon43/config/defaults.yaml`), and last the
method's overlay (`v42.yaml` / `v43.yaml`), which wins (B.2).

| Group | Parameter | v4 | v4.2 | v4.3 | Source |
|---|---|---|---|---|---|
| Arena | side L, sim units | all: 6.5 m, 2.0 sim units | | | `dycon.yaml:26`, `:304` |
| | observation radius ρ_o (mode A) | all: 0.1 L (arms obs02: 0.2 L) | | | `dycon.yaml:27`; `dycon42/config/v42_obs02.yaml:32` |
| | radio range r_c | all: 0.4 L | | | `dycon.yaml:28` |
| | episode, actions, slots, invaders | all: 145 steps, 5 actions, 6 slots, 1 invader in training | | | `dycon.yaml:29-32` |
| | training teams | all: fixed per episode, n ∈ 3..5, no joins / leaves | | | `dycon.yaml:33-34`, `:240` |
| Radio | loss, delay | all: p ~ U(0, 0.3), d ∈ {0, 1, 2} per episode | | | `dycon.yaml:46-47` |
| Network | hidden, heads | all: 128, 4 | | | `dycon.yaml:79-80` |
| | jobs m | 5 | 5 | 5 | `dycon4/config/v4.yaml:6`; `v42.yaml:16`; `v43.yaml:21` (base: 3, `dycon.yaml:78`) |
| | Q-head reads messages | no (`q_read_psi: false`) | no | no | `v4.yaml:7`; `v42.yaml:17`; `v43.yaml:22` |
| | ψ sent (numbers) | 46 | 47 (+ priority) | 47 | `v4.yaml:10`; `v42.yaml:22`; `v43.yaml:27` |
| | Q-head reads the consensus context | no context; the Q-head reads `[h; z; τ]` (own plan row, decoded target) | yes (`q_reads_ctx: true`; arm noCtxQ: no) | yes | `dycon4/agent.py:1`; `dycon42/config/defaults.yaml:29` |
| | learned response Δ_self | — | yes | **deleted** | `dycon42/agent.py:361`; `dycon43/agent.py:37` |
| | mixer | all: A-QMIX (hypernet hidden 128, embedding 128); arm vdn: sum | | | `dycon.yaml:94`, `:198-199`; `v42_vdn.yaml:18` |
| Map | lifetimes resource / invader / "absent" | all: 60 / 30 / 10 steps (arm noMapMem: 0 / 0 / 0) | | | `dycon4/config/defaults.yaml:32-34`; `v42_noMapMem.yaml:7-9` |
| | map sharing, age scale | all: merged every round (`share_map: true`; arm noMap: false), ages / 10 | | | `dycon4/config/defaults.yaml:7`, `:35` |
| | invader speed, breach radius, scout ring | all: 0.05, 0.12, 0.7 sim units | | | `dycon4/config/defaults.yaml:36-39` |
| Consensus | rounds K | 3 | 3, fixed (`fixed_rounds: true`) | 3, fixed (required, `dycon43/agent.py:191`) | `dycon.yaml:101`; `v42.yaml:13`, `:20`; `v43.yaml:18`, `:25` |
| | rule | logit averaging: α = 0.7, ε = 0.5, ε_loc = 0.5, plan softmax at T_r 1.0 → 0.3 (linear) | max of `p·γ^age`, γ_age = 0.9; learned response in the middle round | max under `(-age, p, priority, index, job)`; γ_age only in round 0 | `dycon.yaml:102-106`, `:305`, `:309`, used at `dycon4/agent.py:73-74`; `dycon42/config/defaults.yaml:15`, `dycon42/belief.py:39`; `dycon43/consensus.py:40-43`, `v43.yaml:5-8` |
| | row expiry τ_exp | all: 3 steps (`expire`) | | | `dycon.yaml:104`; `dycon/modules/consensus.py:270-272` |
| | certainty p | — (rows are logits) | softmax probability (arm flatCert: 1) | softmax probability | `dycon42/config/defaults.yaml:27` |
| | teammates' predictions in the table | — | yes (arm noPred: no) | yes | `dycon42/config/defaults.yaml:25` |
| Exploration | job exploration | all: own job drawn uniformly among the available ones with probability ε | | | `dycon4/config/defaults.yaml:9`; `v42.yaml:7`; `v43.yaml:12` |
| Losses | TD | all: γ 0.99, target network every 200 updates, gradient clip 10 | | | `dycon.yaml:176-178` |
| | plan losses | λ_a 0.01 L_acc, λ_m 0.001 L_MI, λ_c 0.01 L_coh; balance, div, cap off | off (`use_acc/mi/coh: false`, balance / div / cap off) | off (same) | `dycon.yaml:113-118` (not overridden by `v4.yaml`; `docs/ALGORITHMS.md:640`), `v4.yaml:12-14`; `v42.yaml:25-30`; `v43.yaml:30-35` |
| | job loss | λ_job 0.1, β 1.0 (`v4.lambda_job`) | λ_job 0.1, β 1.0 (`v42.lambda_job`; `v4.lambda_job: 0`) | same as v4.2 | `dycon4/config/defaults.yaml:12`, `:14`; `dycon42/config/defaults.yaml:16-17`, `v42.yaml:6`; `v43.yaml:11` |
| | prediction loss L_pred | — | λ_pred 0.1 | 0.1 | `dycon42/config/defaults.yaml:18` |
| | intent loss L_int | — | λ_int 0.1, windows 8 steps late, reach 0.1 sim units | same | `dycon42/config/defaults.yaml:19-21` |
| | map loss L_map | — | 0.1, only in arm lmerge | — | `dycon42/config/defaults.yaml:23-24` |
| | diagnostic colour head L_target | all: λ_t 0.01, when the batch has target labels | | | `dycon.yaml:125-126`; `dycon/learner.py:401` |
| Training | steps, envs, updates | all: 7.5 M environment steps, 8 envs, one update every 100 steps, checkpoint + Val every 100 k | | | `dycon.yaml:167-168`, `:179`, `:197` |
| | optimiser, batch, buffer | all: RMSprop 3e-4 (α 0.99, ε 1e-5), batch 256, 1e5 windows | | | `dycon.yaml:171-175` |
| | exploration schedule | all: ε 1.0 → 0.05, exponential | | | `dycon.yaml:169-170` |
| | replay windows | float32 | float16 (except the reward) | float16 | `dycon42/install.py:17-18` |
| Protocol | seeds | 6-seed arms: 1001-1011 (odd); `+` runs: 12 seeds, 1001-1023 (odd) | | | `scripts/chain_arm.sh:23`; per-seed line of `results/2026-12-06_seeds12/data/seeds12_compare_S5.txt` (was `results_v4/seeds12_compare_S5.txt`) |
| | parallel trainings, RAM | 3 at once under the shared lock; host guard at 55 GiB | | | `chain_arm.sh:21`, `:25`; `host_ram_guard.sh:14` |
| Evaluation | selection, test | all: Val = val35, 200 episodes, M1; S5 1000 stored episodes, greedy; bootstrap 10 000 | | | `dycon.yaml:210`, `:226`, `:229`, `:343-345`; greedy: `dycon4/config/defaults.yaml:10` |
| | outliers, tests | 6-seed arms: 1 seed farthest from the median removed in the trimmed tables; 12-seed runs: 2; Welch t-test vs the reference; paired t-test on the same seeds for v4.2 / v4.3 arms (all seeds kept) | | | `chain_arm.sh:24`; `dycon4/config/excluded_seeds.yaml:5-7`; `dycon4/compare.py:62`; `dycon42/paired.py:1-7` |

Values that differ in an arm only are named in the arm's row of B.7 and in its config file's first line (for example
`dycon42/config/v42_K5.yaml:1`, `v42_noGRU.yaml:7`, `arms/v42_job0.yaml:1`).
