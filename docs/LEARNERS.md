# RL-Hybrid learning methods

All six methods use the same cluster assignment and sinkward forwarding decisions, feasible actions, causal link estimate, reward and radio cost. The eight context features each have three bins. For 12 nodes there are 6,561 context rows and 156 actor/action columns (12 actors × 13 endpoints). Sparse Q values start at zero and each actor owns its own table block. Neural input encodes all 13 candidate feature slots (8 entries each), 13 mask bits and 12 actor identity bits. The networks have 129 inputs and 13 possible outputs.

## Tabular methods and transitions

The common TD update is `Q(s,a) += η [r + γb − Q(s,a)]`, with η = 0.10 and γ = 0.90. The behavior is epsilon-greedy among valid actions, with uniform ties. At round r the exploration probability is `max(0.05, 0.25 * 0.9985^(r−1))`.

| Method | Target contribution b |
|---|---|
| Tabular Q-learning | Maximum value over the next actor's feasible actions. |
| Double Q-learning | Update one table, selected by an independent fair coin. Use its feasible argmax for selection and evaluate that action with the other table. Behavior uses the sum of both estimates. |
| SARSA | Value of the actual epsilon-greedy action selected by the next actor. The router executes that cached action using the same candidate snapshot. |

Successful forwarding to another sensor can lead to the next decision of the same bundle. The old actor's entry is updated and the bootstrap comes from the new actor's block. Cluster membership choices receive immediate feedback and terminate their respective transitions. Sink delivery, channel failure, an empty continuation and the hop limit also terminate without a value bootstrap. When an already paid successful hop leads to a stranded bundle, the existing shared terminal return is the pending reward minus γ times the failure weight. The SARSA trace records ownership, cached action, values, update and decision-log row. Tests reconstruct the final sparse table and match each bootstrap action to the paid next hop.

## Neural learners

| Setting | Double DQN and Dueling DDQN | Discrete SAC |
|---|---|---|
| Architecture | 129→128→128→13 with two ReLU layers. Dueling has a scalar value head and 13 advantages with valid-action mean subtraction. Online and target networks. | Actor, two critics and two target critics, each 129→64→64→13 with two ReLU layers. Critics initialize independently. |
| Trainable parameters | 34,829 (DDQN), 34,958 (Dueling DDQN). Same-sized target stored separately. | 13,325 per network. Actor and two critics total 39,975 trainable values. Target critics store another 26,650. |
| Initialization | He-uniform weights and zero biases. | He-uniform weights and zero biases. |
| Loss and optimizer | Taken-action Huber loss, δ = 1. Adam learning rate 0.001. | Critic half-MSE losses and exact categorical actor objective. Adam rates 0.0003 for the actor and each critic. |
| Adam and clipping | β₁ = 0.9, β₂ = 0.999, ε = 1e−8, global gradient-norm limit 10 per network update. | Same. |
| Replay | Circular capacity 50,000, uniform with replacement, batch 32, warmup 500 transitions. | Capacity 8,192, same sampling, batch size and warmup. |
| Target update | Hard copy every 500 optimizer steps. | Polyak average `target=(1−0.005)*target+0.005*online` for each critic after every batch. |
| Behavior | Masked epsilon-greedy, same schedule and discount as tabular methods. | Masked categorical sampling, γ = 0.90, fixed entropy temperature α = 0.12. |

Each eligible inserted transition after warmup yields one batch update. DDQN selects a valid argmax with the online network and evaluates it with the target network. Dueling DDQN uses the same target and computes `Q = V + A − mean_valid(A)`. Terminal samples use the reward alone.

The SAC actor subtracts the maximum valid logit before applying softmax. Its update uses:

~~~text
V(s') = sum_valid pi(a'|s') [min(Q1_target(s',a'), Q2_target(s',a')) − alpha log pi(a'|s')]
y = r + gamma V(s')  (nonterminal),  y = r  (terminal)
J_actor = mean_batch sum_valid pi(a|s) [alpha log pi(a|s) − min(Q1(s,a),Q2(s,a))]
~~~

The critics regress onto a frozen target. The actor differentiates under a fixed critic minimum. Write `u_a = α log π_a − min(Q1,Q2)_a`. Its logit derivative for one sample is `π_a [u_a − sum_j(π_j u_j)]`. Invalid slots contribute zero. A singleton mask has probability one and zero entropy. The all-invalid mask is safe for a terminal state and invalid for a nonterminal action or target. Policy entropy stays internal to SAC learning and reported diagnostics.

## Randomness and cost

The hybrid behavior, model/Double-Q coin and replay use separate mrg32k3a substreams with generator seed 1. For seed s and learner index i in the configured order, the IDs are `32*s+4*(i−1)+{1,2,3}`. Scenario streams are separate. Standalone RL-Hybrid uses the same tabular implementation and stream. The distinct streams change individual draws from the earlier foundation without changing the learners' equations.

For K feasible actions, tabular greedy selection and the Q-learning/Double-Q backup scan O(K) values. SARSA updates in O(1) arithmetic after the behavior action has been selected. A dense network with P parameters takes O(P) arithmetic for a forward pass and O(BP) per batch of B. Dueling adds valid advantage aggregation. SAC uses actor-only inference and trains three networks with two target evaluations and categorical expectations. G9 distinguishes host runtime from table capacity, sparse storage at the final seed checkpoint, and estimated persistent neural and replay storage. Training model estimates include targets and Adam moments. Scratch buffers, activations and framework overhead are excluded.

## Method references

- Sutton and Barto, *Reinforcement Learning: An Introduction*, 2nd ed. (2018). [MIT Press](https://mitpress.ublish.com/book/reinforcement-learning-an-introduction-2)
- van Hasselt, Guez and Silver, *Deep Reinforcement Learning with Double Q-Learning* (2016). [AAAI proceedings](https://doi.org/10.1609/aaai.v30i1.10295)
- Wang et al., *Dueling Network Architectures for Deep Reinforcement Learning* (2016). [Paper](https://arxiv.org/abs/1511.06581)
- Christodoulou, *Soft Actor-Critic for Discrete Action Settings* (2019). [Preprint](https://arxiv.org/abs/1910.07207)
