# Periyar adaptive routing — Final MATLAB V3 project report

The primary results are the corrected, paired 9 December 2026 evaluation with the accepted Efficiency policy for RL-PEGASIS. [Validation and provenance](VALIDATION_REPORT.md)

## Objective and scope

The study compares routing strategies for a battery-powered wireless sensor network replaying monthly Periyar River water-quality reports. It asks how routing and learning choices trade off delivery coverage, first and later node failures, radio energy and computation. V3 retains the V2 clustering and chain baselines, their RL extensions and the four existing RL-Hybrid learners, and adds SARSA and Discrete SAC. The guide comparison uses Tabular Q-learning, DDQN, SARSA and SAC. A second comparison includes all six learners.

V2 used a 2025 ten-station workload and different scenario details. V3 uses the 2024 twelve-station workbook, new synthetic geometry and corrected accounting and RNG. Differences between V2 and V3 cannot isolate the effect of one algorithm. The original V2 files and original Git history were preserved.

## Dataset and workload

The 2024 workbook contains 3,276 long-form parameter records, 31 parameters, one sheet and 12 monthly reports. Node IDs 1–12 correspond to **AMR, FAP, KUT, ELF, MUT, VET, IRE, FAU, BIN, SUC, CMRL, TCC**. Complete measured pH, conductivity and TDS are required to offer a report. BDL has a normalized numeric zero and a separate status, and is excluded under that rule. Missing and invalid values remain absent. The October month is used without resolving or inventing a sampling date. The scheduler allocates 41 or 42 rounds to each month, across rounds 1–500. Six missing July station-months suppress 246 of 6,000 nominal slots, leaving 5,754 eligible reports. Repeat reports reference the same station-month observations. This is a retrospective traffic replay. [Dataset and checksum](DATASET_2024.md)

## Network, radio and routing protocols

Twelve sensors sense and forward, with no dedicated relays. Each starts with 2 J. Positions are synthetic station-order samples in a 600 × 50 m rectangle, with node 13 representing the sink at (600, 25) m. A report contains 4,000 modeled bits. For a bundle of m reports, $k=4,000m$. The first-order model charges $E_{TX}=k(E_{elec}+E_{fs}d^2)$ below $d_0=\sqrt{E_{fs}/E_{mp}}$, and uses the $E_{mp}d^4$ term from that threshold onward. $E_{RX}=kE_{elec}$. Fusion where applicable uses 5 nJ/bit. Frame delay equals $k/250,000 + 0.005 + d/(3×10^8)$ seconds with $d$ in meters. A delivered report accumulates every frame delay on its path. The result omits contention, idle listening and retransmissions. [Simulation parameters](SIMULATION_MODEL.md)

| Method | Role and route |
|---|---|
| LEACH | Rotates cluster-head eligibility, assigns to the nearest elected head and sends head bundles directly to the sink. |
| DEEC | Uses residual energy to weight cluster-head election, then uses the same cluster transport pattern. |
| PEGASIS | Builds a greedy chain over the live nodes, forwards from both ends and rotates the leader that transmits to the sink. |
| RL-LEACH | Learns acceptance or refusal of a cluster-head role within the LEACH design. |
| RL-DEEC | Learns an adjustment for energy-weighted head election. |
| RL-PEGASIS | Scores leaders by distance-prior delivery, bundle cost, residual-energy pressure and recent leader duty. Learns corrections from realized outcomes. |
| RL-Hybrid | Learns cluster assignment and routes aggregated traffic through feasible sinkward hops. |

## RL-Hybrid decision model

A source joins a feasible head or keeps its own report. A head aggregates reports. Each subsequent decision chooses a live, unvisited, affordable relay strictly closer to the sink or selects the sink directly. The estimate $\hat{q}=(S+2p_0)/(A+2)$ combines physical successes $S$, paid attempts $A$ and the geometry prior $p_0$. The frame outcome is read after paying TX. A relay needs enough RX and aggregation energy for the entire bundle. The router uses a 0.50 quality threshold and a nominal 15-hop cap. The state encodes actor energy, candidate energy, quality, distance, sinkward progress, reliability, forwarding load and remaining hops in ternary bins.

For the forwarding reward, define $q$ as the estimated quality, $e$ as spent joules divided by 0.001 J and clipped to [0,1], $p$ as signed normalized progress, $f$ as the recipient residual-energy fraction, and $u$ as normalized forwarding load. A successful relay earns $0.15q+0.15p+0.10f+0.10(1-u)-0.10e-0.05$. Delivery earns $2+0.15q-0.10e-0.05$ and a failed paid hop earns $-1-0.10e$. Cluster self-assignment has zero reward. Membership uses immediate feedback. A successful relay can start a successor decision at another actor; sink delivery, failures and stranded paths end the current bootstrap.

## Learning algorithms and equations

The common tabular TD increment is $\eta[r+\gamma b−Q(s,a)]$, with η=0.10 and γ=0.90. Tabular Q uses the next valid maximum. Double Q chooses in one table and evaluates with the other. SARSA selects the next feasible action under its epsilon-greedy policy and executes that same action, using its value for the bootstrap. Per-node Q ownership is maintained across a relay handoff. An environmental terminal event uses immediate terminal feedback without a successor value.

DDQN uses online masked argmax and target evaluation $\gamma Q_{\text{target}}(s',\arg\max_{\mathrm{valid}}Q_{\text{online}}(s',a'))$ on live transitions. Dueling DDQN separates state value and advantages with valid-action mean subtraction. SAC uses a masked categorical actor, independent critics and Polyak target critics. Its soft target is $r+\gamma\sum_{\mathrm{valid}}\pi(a'|s')[\min(Q'_1,Q'_2)-\alpha\log\pi(a'|s')]$. The actor minimizes the exact categorical expectation of $\alpha\log\pi-\min(Q_1,Q_2)$. The SAC entropy coefficient is 0.12. These are implementations of established learning methods. [Equations, exact settings and references](LEARNERS.md)

## Evaluation and definitions

Five seeds (42–46) were paired across 500 rounds. Each seed provided the same topology, workload and channel realizations to each method. Learner randomness used separately assigned streams. The audit kept the configured production hyperparameters fixed. The submission uses 65 method-seed entries. The Efficiency update recomputed only the five RL-PEGASIS entries on matching saved scenarios and retained all other entries. Efficiency was selected on development seeds 47–50; the evaluation seeds 42–46 had already been inspected. The five Tabular Q comparison rows reuse RL-Hybrid's exact results. The stored alias has no independently measured runtime.

Delivery ratio is delivered divided by eligible offered reports (5,754 per seed), regardless of node availability. Source PDR is delivered divided by reports generated by operational sensors. It includes unattempted generated reports in the denominator. Energy per delivery uses total spent radio and fusion energy, including unsuccessful activity. Usable energy includes only operational batteries. FNF/HNF/LNF are the first end-of-round counts below 12, at most 6 and zero. Failures that were not reached are right-censored at 500. Delay averages delivered reports. Across-seed SD is descriptive. Paired differences compare the same exogenous seed, with algorithm-specific learner draws.

## Results and interpretation

Table entries are mean ± sample SD over seeds 42–46. Delay is weighted by delivered reports within each seed. † Tabular Q-learning reuses the RL-Hybrid outcome and its measured runtime. Conventional PEGASIS retains its original host timing. Updated RL-PEGASIS and the other corrected entries use timing from their respective follow-up or audit sessions.

| Method | Delivery (%) | Source PDR (%) | Nodes at 500 | Residual (J) | mJ/delivery | Delay (ms) | MATLAB s |
|---|---:|---:|---:|---:|---:|---:|---:|
| LEACH | 18.48 ± 7.07 | 64.90 ± 3.57 | 2.2 ± 1.3 | 4.75 ± 2.59 | 20.77 ± 9.06 | 75.2 ± 17.3 | 0.029 ± 0.021 |
| DEEC | 17.42 ± 8.69 | 62.47 ± 10.15 | 1.8 ± 1.3 | 4.62 ± 1.89 | 27.07 ± 20.70 | 79.4 ± 12.9 | 0.025 ± 0.008 |
| PEGASIS | 20.28 ± 4.42 | 63.57 ± 3.98 | 2.6 ± 0.9 | 8.53 ± 2.69 | 13.95 ± 4.81 | 132.5 ± 26.8 | 0.090 ± 0.111 |
| RL-LEACH | 23.28 ± 4.03 | 65.91 ± 3.69 | 2.4 ± 1.1 | 4.64 ± 2.11 | 14.83 ± 3.17 | 89.3 ± 16.1 | 0.075 ± 0.026 |
| RL-DEEC | 24.20 ± 5.16 | 67.60 ± 3.07 | 2.2 ± 1.5 | 3.87 ± 1.74 | 15.10 ± 4.00 | 90.1 ± 21.1 | 0.065 ± 0.020 |
| RL-PEGASIS | 30.39 ± 8.93 | 52.05 ± 7.35 | 3.0 ± 3.5 | 4.98 ± 3.14 | 11.91 ± 4.44 | 396.1 ± 110.6 | 0.098 ± 0.017 |
| RL-Hybrid | 19.57 ± 7.33 | 24.14 ± 10.32 | 8.6 ± 1.1 | 9.18 ± 1.55 | 14.57 ± 4.94 | 61.6 ± 19.7 | 1.290 ± 0.212 |
| Tabular Q-learning † | 19.57 ± 7.33 | 24.14 ± 10.32 | 8.6 ± 1.1 | 9.18 ± 1.55 | 14.57 ± 4.94 | 61.6 ± 19.7 | 1.290 ± 0.212 |
| Double Q-learning | 23.78 ± 7.74 | 29.09 ± 9.15 | 8.6 ± 2.5 | 9.47 ± 2.02 | 11.92 ± 5.03 | 71.9 ± 17.5 | 1.402 ± 0.305 |
| Double DQN | 26.61 ± 8.76 | 32.97 ± 8.86 | 7.8 ± 2.2 | 7.67 ± 2.07 | 11.42 ± 3.12 | 81.5 ± 14.3 | 13.052 ± 2.381 |
| Dueling DDQN | 23.57 ± 10.70 | 28.39 ± 10.95 | 7.8 ± 2.3 | 7.93 ± 2.26 | 13.40 ± 4.87 | 80.3 ± 22.6 | 15.479 ± 2.740 |
| SARSA | 20.86 ± 6.71 | 25.24 ± 7.44 | 8.6 ± 1.5 | 8.61 ± 3.14 | 13.90 ± 4.85 | 67.1 ± 17.4 | 1.532 ± 0.070 |
| Discrete SAC | 22.08 ± 7.43 | 28.06 ± 8.20 | 7.8 ± 1.3 | 9.18 ± 2.42 | 12.50 ± 3.66 | 76.8 ± 14.7 | 21.338 ± 3.299 |

Failure means and SD use observed events. A count below 5 indicates right-censoring at round 500. A single observed event has no sample SD.

| Method | First failure | Half-node failure | Last-node failure |
|---|---:|---:|---:|
| LEACH | 7.2 ± 4.9 | 43.6 ± 23.6 | >500 (0/5) |
| DEEC | 7.4 ± 6.7 | 42.6 ± 20.0 | 177 (1/5) |
| PEGASIS | 3.4 ± 5.4 | 57.2 ± 27.8 | >500 (0/5) |
| RL-LEACH | 6.2 ± 4.0 | 103.0 ± 42.4 | >500 (0/5) |
| RL-DEEC | 6.4 ± 6.2 | 106.2 ± 116.3 | 375 (1/5) |
| RL-PEGASIS | 211.4 ± 127.8 | 227.3 ± 94.1 (4/5) | 286 (1/5) |
| RL-Hybrid | 91.4 ± 61.0 | >500 (0/5) | >500 (0/5) |
| Double Q-learning | 107.4 ± 50.7 | 228 (1/5) | >500 (0/5) |
| Double DQN | 113.0 ± 91.8 | 296 (1/5) | >500 (0/5) |
| Dueling DDQN | 123.0 ± 129.4 | 370 (1/5) | >500 (0/5) |
| SARSA | 73.2 ± 45.7 | >500 (0/5) | >500 (0/5) |
| Discrete SAC | 94.2 ± 95.7 | 381 (1/5) | >500 (0/5) |

### Reading G1–G9

| Graph | Observed result |
|---|---|
| G1 | RL-Hybrid retains 8.6 operational nodes at round 500, compared with 1.8–2.6 for conventional routing. Its paired gain over PEGASIS is +6.0 ± 2.0 final nodes with −0.71 ± 6.41 pp delivery. |
| G2 | RL-LEACH gains +4.80 ± 4.17 pp delivery over LEACH, with gains in all five pairs. |
| G3 | RL-DEEC gains +6.77 ± 4.07 pp over DEEC in all five pairs and leads the seven routing entries in source PDR. |
| G4 | Updated RL-PEGASIS gains +10.11 ± 7.20 pp delivery in all five pairs over conventional PEGASIS and uses less energy per delivery on average. Round-380 and final availability improve in the mean. Seed 46 contributes most of the late gain, seed 42 shuts down earlier, and source PDR and delay worsen. |
| G5 | RL-Hybrid leads routing availability at 4,916 of 6,000 possible node-rounds. RL-PEGASIS leads delivery and mean EPR among the seven routing entries. |
| G6 | DDQN delivers 26.61% versus Dueling DDQN at 23.57%. Dueling retains 132.4 more node-rounds on average, and both end at 7.8 nodes. |
| G7 | DDQN leads mean delivery and source PDR in the guide comparison. SARSA and Tabular Q share the highest final count of 8.6, with much shorter host runtimes. |
| G8 | DDQN leads delivery, source PDR, and energy per delivery among the six learners. Dueling DDQN leads mean operational node-rounds (4,935.6) and first failure (123 rounds), with high variation. |
| G9 | Tabular learners ran in roughly 1.3–1.5 s per seed, vs 13–21 s for neural learners. SAC has smaller inference and replay storage than DDQN but the highest measured runtime. |

First failure, cumulative availability and final-node count describe different parts of lifetime. Among all entries, RL-DEEC supplies the highest source PDR (67.60%). Among hybrid learners DDQN supplies the highest source PDR (32.97%). RL-PEGASIS delivers the highest mean share of eligible traffic (30.39%); DDQN uses the least energy per delivered report (11.42 mJ) overall. The four cluster implementations' deterministic outcomes survive the bug fix in this evaluation even though the forced low-energy fixture exercises a case that changes behavior.

### Paired learning comparisons

- **SARSA and Tabular Q.** SARSA gains +1.29 ± 7.26 pp delivery (4/5 pairs) and ties final availability. First failure is 18.2 rounds earlier on average. SARSA and Tabular Q remain low-compute alternatives.
- **DDQN and Tabular Q.** DDQN gains +7.05 ± 4.05 pp delivery and uses 3.15 ± 2.90 mJ less per delivered report. Both improve in all five pairs. It retains 0.8 fewer final nodes and takes 13.05 s versus 1.29 s on this host, about 10× the time.
- **SAC, Tabular Q, and DDQN.** SAC gains +2.52 ± 7.64 pp vs Tabular Q (4/5) and loses −4.53 ± 7.34 pp vs DDQN (gains in 1/5). It matches DDQN's final mean and takes 21.34 s. Mean observed policy entropy is 0.695 nats across seed means. These results compare complete policies. An entropy-only effect requires a controlled ablation.
- **Dueling and DDQN.** Dueling's paired delivery difference is −3.04 ± 6.11 pp (gains in 2/5). It raises EPR by 1.98 ± 3.95 mJ, has a higher mean runtime and has better cumulative availability. Equal final mean values mask different trajectories.
- **Practical choice under compute constraints.** Double Q-learning reaches 23.78% delivery, 8.6 final nodes and 11.92 mJ per delivery in 1.40 s per seed. Its extra sparse table costs memory. Single-table Q-learning has a smaller footprint and lower runtime, while DDQN gives better mean delivery and EPR at greater compute cost. Prioritize the application metric when selecting a learner.

### Computational storage estimates

Tabular sizes use the mean final MATLAB sparse footprints. Neural estimates count stored double precision weights, targets and Adam moments plus configured replay arrays. Intermediate activations and platform overhead are excluded.

| Learner | Q slots | Trainable parameters | Policy (KiB) | Training state incl. replay (MiB) | Replay (MiB) |
|---|---:|---:|---:|---:|---:|
| Tabular Q-learning | 1,023,516 | 0 | 12.99 | 0.013 | 0.00 |
| Double Q-learning | 2,047,032 | 0 | 20.52 | 0.020 | 0.00 |
| Double DQN | 0 | 34,829 | 272.10 | 51.083 | 50.02 |
| Dueling DDQN | 0 | 34,958 | 273.11 | 51.087 | 50.02 |
| SARSA | 1,023,516 | 0 | 12.52 | 0.012 | 0.00 |
| Discrete SAC | 0 | 39,975 | 104.10 | 9.314 | 8.20 |

The [latest results MAT](../results/results.mat), [analysis CSVs](../results/analysis/), and [G1–G9 PNG/FIG files](../figures/) are the submission artifacts. G4 and G5 use the RL-PEGASIS recheck; all other figures retain their audited PNG/FIG bytes. CSVs provide paired differences, training and resource data.

## Validation and limitations

The independent auditor rebuilt the rate, energy, availability, delay and failure metrics from 65 checkpoint rows and compared them to each CSV and saved figure. MATLAB validation covered detached successor ownership and actual executed SARSA hops, SAC targets and finite differences through the actor and two critics, verified policy masking, real replay/optimizer work, full-bundle accounting, causal information use and shared seed draws. Corrected DDQN, Dueling DDQN and SAC executed 6,796–11,859, 7,853–12,288 and 6,639–10,025 gradient steps per seed, respectively. [Validation evidence](VALIDATION_REPORT.md)

The 12 positions and channel are synthetic and use no measured GPS or field RSSI. A repeated station-month reporting opportunity remains one water-quality observation. Five paired seeds support descriptive comparison. Real-world coordination, contention, idle power, retries, field coverage and hardware requirements are unmeasured. Measured wall time refers to the running MATLAB solver, including online training. V2 and V3 differ in workload, node count, topology, channel streams and corrected simulator behavior. Their aggregate differences do not isolate the effect of any one change.

## Conclusion

The corrected experiment supports a trade-off among delivery, battery use, availability and computation. RL-Hybrid offers the strongest lifetime among the seven routing protocols. RL-PEGASIS leads scheduled-report delivery, and RL-DEEC leads source PDR. DDQN leads delivery among learners and EPR across all entries. Double Q-learning is a lower-compute alternative with good observed results across those metrics. The follow-up RL-PEGASIS leader policy improves mean sustained availability, final availability, delivery and EPR. The larger cross-seed spread, lower source PDR, greater delay and earlier seed-42 shutdown qualify that result.
