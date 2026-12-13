# Two-stage unsupervised band selection with deep reinforcement learning

**Folder:** `algorithms/drl2s/` (`config.py`, `implementation.py`, `pipeline.py`, `main.py`)
**Family:** reinforcement learning, sequential decision making. **Unsupervised:** no labels anywhere.
**Paper:** Y. Guo, Q. Wang, B. Hu, X. Qian, H. Ye, "Two-Stage Unsupervised Hyperspectral Band Selection Based
on Deep Reinforcement Learning", *Remote Sensing* 2025, 17(4), 586. <https://doi.org/10.3390/rs17040586>

## 1. The idea in one paragraph

A person choosing bands by hand picks them one at a time and asks each time: *does this band add information
the bands I already have do not carry?* This method trains an **agent** to make that sequence of choices.
Stage 1 first throws away noisy bands, so the agent never wastes choices on them. Stage 2 lets a Soft
Actor-Critic agent build the subset band by band. It is rewarded for every step that raises the subset's
Optimum Index Factor (high band variance, low inter-band correlation). The agent learns a selection policy
instead of following a fixed heuristic.

## 2. Stage 1: SNR-based removal of noisy bands

For every band (original values):

1. Run the Canny edge detector (σ = 1) on the band, split it into m × m blocks (m = 8) and drop blocks that
   contain an edge. The remaining blocks are homogeneous, so their variation is noise rather than scene
   structure.
2. Take the local standard deviation (LSD) of every remaining block.
3. Bin the LSD values into equal-width intervals (150). The noise level is the mean LSD of the most populated
   interval. This is the classic homogeneous-block noise estimator (Gao 1993).
4. SNR = 10 · log10(mean of the band / noise) [dB].

Bands with **SNR below the mean SNR of all bands are removed**. The rest form the candidate set B, with n bands.
The table is written to `selection/stage1_snr.csv`.

There is one safeguard of our own. If fewer than 1.2 × K_max bands survive, the highest-SNR removed bands are
added back, so every K can still be chosen. This only happens on small multispectral cubes, and it is logged
and marked `added_back`.

## 3. Stage 2: band selection as a Markov decision process

| Element | Definition |
|---|---|
| State s_t | binary vector of length n; 1 = band already selected |
| Action a_t | one band **not yet** selected (selected bands are masked out of the policy) |
| Transition | s_{t+1} = s_t + e(a_t) (deterministic) |
| Reward | r_t = β · (OIF(s_{t+1}) − OIF(s_t)), β = 1000 |
| Episode | K actions; the episode return equals β · OIF(final subset) |

The **Optimum Index Factor** (Chavez et al. 1982) is

```
OIF(S) = Σ_{i∈S} σ_i  /  Σ_{i<j∈S} |r_ij|
```

where σ_i is the standard deviation of band i (min-max scaled data) and r_ij is the correlation coefficient
between bands i and j. A large numerator means informative bands, and a small denominator means little
redundancy. OIF is undefined for fewer than 2 bands, so we set it to 0 there. The first action gets reward 0
and is learned through the discounted future rewards (γ = 0.99).

### The agent: Soft Actor-Critic for discrete actions

| Component | Here |
|---|---|
| Actor π(a\|s) | 3 fully connected layers (ReLU after the first two), softmax over the unselected bands |
| Critics | two Q networks + two target networks (soft update τ = 0.005); clipped double-Q (min of the two) |
| Entropy temperature α | learned automatically; target entropy = −n (as in the paper) |
| Optimiser | Adam; actor 3e-4, critics 3e-3, α 3e-4 |
| Replay | 100 000 transitions, batch 128, 1000 random warm-up steps, 1 update per step |
| Training | 300 episodes per K |
| Result | greedy rollout of the trained actor (argmax at every step) → K candidate bands → original band indices |

Discrete SAC updates:

```
target   y = r + γ (1 − done) Σ_a' π(a'|s') [ min_i Q_i^targ(s', a') − α log π(a'|s') ]
critics  minimise (Q_i(s, a) − y)²
actor    minimise Σ_a π(a|s) [ α log π(a|s) − min_i Q_i(s, a) ]
alpha    minimise −log α · ( Σ_a π log π + target_entropy )
```

The paper describes the critic as giving a scalar Q(s, a). Here each critic outputs Q(s, ·) for all n actions
at once, the usual discrete-SAC form (Christodoulou 2019). It is the same quantity, one value per action.

## 4. What is new compared with the methods already in the project

| | GA / PSO / ACO / SA | **Two-stage DRL** |
|---|---|---|
| How a subset is built | whole subsets are mutated or moved at random | **one band at a time**, each choice conditioned on the bands already chosen |
| What is learned | nothing; the search starts again for every run | a **policy** (neural network) that has learned which band to add next in which situation |
| Noise handling | none | explicit SNR pre-filter (stage 1) |
| Objective | reconstruction fitness | OIF (variance / redundancy), no labels, no reconstruction model |

## 5. Settings (`algorithms/drl2s/config.py`)

Values stated in the paper are marked [P]: β = 1000, the learning rates, γ = 0.99, τ = 0.005, the target entropy,
the 3-layer networks and the SNR ≥ mean rule. The rest are our own choices, marked [ours]: the block size m,
the Canny σ, the number of LSD bins, the hidden width, the number of episodes, the batch, the buffer and the
warm-up. We couldn't find those values in the parts of the paper we could read.

`SHARE_POLICY_ACROSS_K = True` trains one agent for K_max and uses the first K choices of its greedy rollout for
every smaller K. This is much faster, but it deviates from the paper, so it is off by default.
`FINAL_POLICY = "best_episode"` returns the best-OIF subset met during training instead of the greedy rollout.
Both values are always recorded (`greedy_OIF`, `best_episode_OIF`).

## 6. Outputs (`outputs/<dataset>/drl2s/`)

* `selection/stage1_snr.csv`: SNR per band, kept / added back.
* `selection/selected_bands.csv`: K, bands, names, time, greedy / best OIF, number of candidates.
* `training/training_history.csv`: per episode: return, OIF, α, critic and actor loss.
* `metrics/`, `graphs/`, `metrics_report.txt`, `metrics.json`, `run.log`, in the same form as for CHBS.

## 7. Limitations

* The slowest part of the package. For a 145×145×200 cube on a laptop CPU, one K = 30 run of 300 episodes took
  about 75 s; all K values together take roughly 10 minutes. A GPU (`--device cuda`) helps.
* OIF only looks at second-order statistics (variance, correlation). It cannot see class structure, so it can
  prefer high-variance bands that do not separate classes.
* RL training is noisy: different seeds can give different subsets. Compare `greedy_OIF` with
  `best_episode_OIF` to see whether the policy matched the best subset it found during training.
* With 12 Sentinel-2 bands the MDP is tiny. The method was designed for 100+ bands.
