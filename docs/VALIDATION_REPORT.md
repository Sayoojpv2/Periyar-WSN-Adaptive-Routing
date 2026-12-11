# MATLAB V3 foundation validation

Executed on 8 December 2026 with MATLAB R2026a and no extra toolboxes. Reproduce from the project root.

```matlab
addpath('tests')
validate_foundation
```

| Check | Outcome |
|---|---|
| Workbook and normalized measurements | PASS. Exact SHA-256, single-sheet schema, 3,276 records, 31 parameters, station ID/code correspondence, 415 BDL zeros with retained status, and 842 missing/invalid values represented as NaN. Fixtures distinguish measured zero, BDL, instrument flags, blanks, conflicting numeric values and July text flags. |
| Workload and provenance | PASS. All month boundaries, 5,754 eligible and 6,000 nominal slots, six missing July station-months, unresolved October dates, repeated reports pointing to the same original rows, and measured-value correspondence. |
| Geometry and channel | PASS. Twelve synthetic nodes in station order, 12×13×15 channel cube, exact same-seed repeatability and no caller RNG changes during scenario generation. Reconstructed the full 15-round channel draws for seeds 42 and 43 from distinct recorded substreams and checked that no shifted cube was reused. |
| Energy and bundle delay | PASS. Relay and sink TX reject a sender able to pay for only one report. Relay RX plus fusion must fit the entire bundle. Exact-affordability cases pass. Forced-success, colocated three-report fixtures verify modeled end-to-end delay through all seven routing protocols. |
| Report metrics and integration | PASS. One seed (42), 15 rounds, 11 run entries on a shared scenario and 180 offered reports. Per-round report conservation, energy closure, monotonic energy/operational status, and separate nominal/offered/generated denominators. Explicit ratio fixture checks zero denominators and round- vs report-weighted delay. Tabular comparison and standalone RL-Hybrid metrics are identical. |
| Causality and learner compatibility | PASS. Changing success outcomes from round eight onward leaves the tabular route trace, energy and deliveries for rounds 1–7 bit-identical. Q shape 6,561×156, valid actions 1–13 and neural dimensions 129→13. DDQN masked selection, target evaluation, terminal reward, dueling aggregation and finite-difference gradient checks pass. |
| Short neural training | PASS. For short test coverage only, replay warmup was 32, capacity 128 and target-copy interval 8. Double DQN completed 301 optimizer updates and 37 target copies. Dueling DDQN completed 329 updates and 41 target copies. Parameters remained finite. The production hyperparameters were not changed. |

MATLAB Code Analyzer parsed all 24 MATLAB files without parse diagnostics.

The first expanded fixture run exposed a variable-name collision in the adapted DDQN self-test. The variable was corrected and the full suite was rerun successfully. The checks produced no saved routing results or figures. The 500-round performance benchmark, publication figure rendering, SARSA and Discrete SAC are outside the validated scope.

## 9 December 2026 — Final learner and artifact gates

The master task started at 07:40:30 IST from foundation commit `49161acb25d2a1aef491a7d87a05750631310b75`. The gates ran before the production evaluation.

| Check | Outcome |
|---|---|
| SARSA numerical and route trace | PASS. Reconstructed every tabular update from seed 47's terminal and nonterminal transitions, checked the actual next-hop log rows, actor ownership, valid action IDs, final sparse values, and exact repeatability. |
| SAC mathematical tests | PASS. Stable masked and singleton probabilities, empty terminal masks, hand-calculated twin-critic/entropy targets, finite-difference gradients through actor and both critics, finite values. |
| SAC replay / target tests | PASS. Distinct critic initialization and updates, reproducible replay, circular overwrite, independently updated critics and exact Polyak movements. |
| Existing learners | PASS. Tabular numerical update, both Double-Q update branches and terminal targets, DDQN online valid argmax / target evaluation, dueling aggregation and finite-difference checks. |
| 13-entry smoke test on development seed 47 | PASS (15 rounds). Actual training completed 242 DDQN, 299 Dueling DDQN and 273 SAC batch updates with test replay warmup 32. Eleven seconds for the complete validation run. These short-test overrides affect coverage only. Production settings were fixed before evaluation. |
| Foundation regression | PASS. Re-ran data, month mapping, dimensions, causality, radio, energy and report balances. All 13 entries ran on the same seed 42 scenario. The two tabular entry points agreed. |
| Checkpoint and G7–G9 smoke | PASS. A labeled five-round run on seed 47 exercised partial assembly recovery and the overwrite guard. Saved figure objects and PNG dimensions matched their test result. Visual review found light text from the host graphics theme, so the exporter now explicitly selects the light theme. |
| Frozen V2 baseline | PASS. A read-only rehash matched all 216 original project files and the tracked state was clean at `523dc214ce4e956aa6cc2ff570ae1e09bfe4eb6f`. |

`validate_learners` tests production action and optimizer paths using small, independently seeded fixtures. `validate_artifact_pipeline` exercises saving/resumption, graphic export and verification. The production artifact checks appear below.

## Production results and presentation checks

- **PASS** 65 method-seed entries, five compatible MAT checkpoints, and 60 actual method executions. Per-seed simulation wall times were 131.53, 87.28, 59.33, 51.29 and 76.63 s, 406.06 s combined. The alias rows have blank measured-runtime fields and explicitly point to RL-Hybrid.
- **PASS** Reconstructed each saved channel tensor from the seed metadata. Checked all five-seed per-round counters, masks in training paths, energy and report closure, no negative or increasing node energy, failure timing, and exact denominators. Maximum energy closure error was `2.487e-13 J`, and the error in the source report identities was zero.
- **PASS** DDQN and Dueling DDQN performed optimizer steps on every production seed. Discrete SAC performed 6,214–10,060 updates per seed. Saved occupied training diagnostics were finite. Every final FIG matches the saved mean curves, SD bands, seed bars and summary values; every high-resolution PNG was decoded and visually reviewed.
- **PASS after correction** The first CSV export exposed a row/column mismatch in the weighting of SAC training loss by update count. The analysis-only fix passed on the original MAT. Visual review also found crowded end-of-run table columns in G1–G6. The six affected layouts were adjusted and re-exported using the saved results. No 500-round simulations were repeated.
- **PASS** MATLAB R2026a Update 4 Code Analyzer parsed 32 MATLAB files without syntax diagnostics. The historical V2 source, dataset, figures and results matched the 216-file baseline, and the restricted workbook is excluded from V3 Git.


## 9 December 2026 — Independent audit and targeted correction regression

| Gate | Observed outcome |
|---|---|
| Original solver source and representative replay | Seven physical seed-42 entries compared across all 37 normalized deterministic fields. Original source digests, regenerated geometry, workload and channel cube matched. Saved neural and SARSA traces matched wherever present. |
| Forced P1 fixtures | PASS. Cluster head exhaustion exercised in LEACH, DEEC, RL-LEACH and RL-DEEC. Unattempted reports and energy closed. Near and far physical sink distance produced the expected different ternary bins for the shared hybrid encoder. |
| Re-run of learner and foundation suites | PASS. On-policy SARSA numerical/executed-action trace, DDQN target and Dueling gradients, SAC masked policy/soft target/twin gradients and replay/optimizer tests. All thirteen methods exercised. Corrected production traces have finite losses and 6,796–11,859 DDQN, 7,853–12,288 Dueling and 6,639–10,025 SAC optimizer steps per seed. |
| Corrected checkpoint data | PASS. All 65 entries, 5 seeds and 500 rounds. Verified 5,754 offered reports per method. Same scenario cubes across matched reruns. Exact report closure and maximum energy closure discrepancy 2.42×10⁻¹³ J. |
| Original vs corrected deterministic results | Exact for four cluster methods, PEGASIS pair, RL-Hybrid/Tabular Q, Double Q and SARSA. DDQN, Dueling and SAC changed after the corrected feature. Alias runtime remains absent and comparison runtime uses RL-Hybrid. |
| PEGASIS causal policy experiment | PASS parity: instrumented legacy and no-op rotation exactly reproduced the original saved outcomes for all five original seeds. Rotation matched the conventional protocol in all ten recheck and confirmation scenarios. Both experimental designs failed the prespecified promotion criteria. |
| Graphics | Original G1–G9 values PASS. Original G1–G8 physical display ranges FAIL. Corrected G1–G9 values and display PASS, 474 tagged plot-object checks plus summary/legend checks, and D1 checked against the diagnostic MAT. Visual PNG inspection completed. |
| Recoverable audit script issues | First diagnostic attempt failed because an empty MATLAB struct array had no defined fields. A later handoff failed because a cell of three SHA values expanded into three equivalent struct records. Fixed the container and verified the exact frozen candidate sources before evaluation. Preserved the initial logs. No production reruns were needed for these script issues. |
| Syntax and preservation | Code Analyzer parsed 14 audit MATLAB files. Digest audit passed all 216 frozen V2 files, all 30 original V3 artifacts, and the restricted ignored workbook. |

The original detailed audit and rejected runs are preserved in Git and the recovery ZIP.

## Frozen submission

The 10 December cleanup moved the accepted result MAT, its five checkpoints and analysis tables to `results/`, and the 18 accepted figure files to `figures/`. The saved MAT SHA-256 is `bf934650c93fab925d85bf82b4680bfd160a3642e9a23ee0d0e9589c6f6c171d`. Its 13 entries use the same 500-round environments, paired seeds 42–46 and workload. The checked runner flags select the Efficiency branch in `protocols/RL_PEGASIS.m`. Original source signatures remain in the accepted MAT. Entries for retired utilities refer to the original Git snapshot or the verified recovery ZIP.

The accepted policy was selected using seeds 47–50 and rechecked on the previously inspected seeds 42–46. The reserve TD follow-up failed promotion and stays in the recovery archive. The accepted policy passed report and energy closure, deterministic replay and causal leader selection. The cleaned checkout retains learner, channel-fairness, accounting and artifact regression tests. The [README](../README.md) gives the static artifact verification command and separate reproduction commands.

The V2 freeze covers 216 files and Git commit `523dc214ce4e956aa6cc2ff570ae1e09bfe4eb6f`. Its workspace manifest digest is `df6384e03871da29a8e423c4a72ffe3e857d51054adc777a48202917fe96d006`.
