# RL-Hybrid: Energy-Aware Reinforcement Learning for Adaptive Multi-Hop Routing in Wireless Sensor Networks for Environmental Monitoring

RL-Hybrid studies how battery-powered sensors can keep reporting as links and available energy change. Each source chooses a cluster head, and each head or relay chooses a sinkward hop for its report bundle. The routing filter checks whether nodes can afford the full bundle. Link estimates combine a geometry prior with feedback from attempted transmissions.

## Environmental monitoring applications

| Application | Routing question |
|---|---|
| Water quality | Can stations along a river sustain periodic reporting when direct uploads are costly? The MATLAB case study replays 2024 Periyar River observations. |
| Flood and river level | Can urgent reports reach the sink during bursts and link outages? |
| Landslides | How can sparse hillside stations reach the sink when terrain obstructs direct progress? |
| Forest environment and forest fire | How do vegetation attenuation and alarm traffic affect availability and delay? |
| Precision agriculture | Where does forwarding load concentrate as routes cross a field and crop cover changes? |
| Urban air quality | How do buildings, uneven station density and gateway placement affect delivery? |

The Periyar River workload is the evaluated case. The other applications identify questions for future validation.

## MATLAB experiment

The evaluation uses **12 sensing and forwarding nodes**, **2 J per node**, **500 rounds** and paired seeds **42–46**. Station placement is synthetic. Each seed offers 5,754 eligible reports from the same 2024 workload, and every method within that seed shares the geometry and directed channel realizations.

The routing comparison includes LEACH, DEEC, PEGASIS, RL-LEACH, RL-DEEC, RL-PEGASIS and RL-Hybrid. The shared RL-Hybrid interface compares tabular Q-learning, Double Q-learning, SARSA, Double DQN, Dueling DDQN and discrete Soft Actor-Critic. Tabular Q-learning reuses the identical standalone RL-Hybrid run.

| Comparison | Result across five seeds (mean ± sample SD) |
|---|---|
| Tabular RL-Hybrid | 8.6 ± 1.1 operational nodes at round 500 and 19.57 ± 7.33% eligible-report delivery. Its final operational-node count exceeded all three conventional comparators in each paired seed. |
| Forecast-guided RL-PEGASIS | 30.39 ± 8.93% eligible-report delivery, versus 20.28 ± 4.42% with rotating-leader PEGASIS. Its source-packet delivery ratio was lower (52.05 ± 7.35% versus 63.57 ± 3.98%), and modeled delay increased (396 ± 111 ms versus 132 ± 27 ms). Late survival varied across seeds. |
| Double DQN within RL-Hybrid | 26.61 ± 8.76% eligible-report delivery and 11.42 ± 3.12 mJ per delivered report. Delivery and energy per delivered report improved over tabular Q-learning in all five pairs. |

Eligible-report delivery uses every report offered by the workload as its denominator. Source-packet delivery uses reports generated at operational sources. [Technical results and definitions](docs/FINAL_PROJECT_REPORT.md) · [Analysis tables](results/analysis/)

![Five-seed comparison of PEGASIS and RL-PEGASIS](figures/G4_PEGASIS_vs_RL_PEGASIS.png)

### Computational cost

Tabular policies scan the feasible actions and store sparse values. Double Q-learning maintains two value tables. The neural learners evaluate shared networks and train with replay. On the measured MATLAB host, Double DQN took **13.05 ± 2.38 s per seed**, compared with **1.29 ± 0.21 s** for tabular Q-learning. The resource comparison separates measured host execution time from estimated policy storage, training storage and replay allocation. [Learner specifications](docs/LEARNERS.md) · [Six-learner dashboard](figures/G8_All_Six_Learners.png) · [Resource dashboard](figures/G9_Compute_and_Resources.png)

## Run and verify

1. Supply the checksum-matched 2024 workbook in `data/input/`. The restricted workbook is excluded from Git. The [dataset instructions](docs/DATASET_2024.md) give its exact filename, checksum and provenance.
2. In MATLAB R2026a, open [`MAIN.m`](MAIN.m) and click **Run**.

Each invocation starts a fresh simulation and opens all nine dashboards. It writes results, analysis tables, PNGs and editable FIGs into a new timestamped folder under `runs/`.

The accepted [results MAT](results/results.mat), [five seed checkpoints](results/results.checkpoints/) and [G1–G9 figure collection](figures/) can be inspected without the workbook. To validate those artifacts from the project root:

```matlab
addpath('utils','tests')
verify_final_artifacts(fullfile(pwd,'results','results.mat'),fullfile(pwd,'figures'))
```

| Path | Purpose |
|---|---|
| [`protocols/`](protocols/) | Routing policies and the six learning methods |
| [`simulation/`](simulation/) and [`utils/`](utils/) | Dataset and workload processing, channel and radio model, experiment runner and plot tools |
| [`tests/`](tests/) and [`docs/`](docs/) | Validation tests, model specifications and reproducibility notes |
| [`results/`](results/) and [`figures/`](figures/) | Accepted numerical outputs and all nine PNG/FIG dashboard pairs |

The imported implementation comes from MATLAB source commit `fe43f5ab0758962f481f88158a966335d4cb3733`. The accepted result bundle has SHA-256 `bf934650c93fab925d85bf82b4680bfd160a3642e9a23ee0d0e9589c6f6c171d`. The previous ten-node implementation is preserved at the `matlab-10-node-baseline` tag.

## Research limitations

The evaluation uses five paired simulations, synthetic positions and channels, repeated monthly samples and simplified radio-energy accounting. The forecast-guided RL-PEGASIS policy was selected on development seeds 47–50, then rechecked on previously inspected seeds 42–46. It missed the stricter source-delivery criterion. Comparisons between complete routing designs do not isolate the effect of learning. Costs of coordination, sensing and contention, and performance on physical sensor nodes remain to be measured. [Validation and provenance](docs/VALIDATION_REPORT.md) · [Simulation assumptions](docs/SIMULATION_MODEL.md)

## Research manuscript

*RL-Hybrid: Energy-Aware Reinforcement Learning for Adaptive Multi-Hop Routing in Wireless Sensor Networks for Environmental Monitoring* describes the routing policy, the Periyar workload, the paired learner comparison and validation needs for other sensing applications. The manuscript is held privately pending coauthor permission and confirmation of the intended publication requirements.
