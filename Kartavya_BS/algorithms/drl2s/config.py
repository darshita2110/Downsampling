"""
Two-stage unsupervised band selection with deep reinforcement learning - settings.

Source: Guo, Wang, Hu, Qian, Ye - "Two-Stage Unsupervised Hyperspectral Band Selection Based on Deep
Reinforcement Learning", Remote Sensing 2025, 17(4), 586, https://doi.org/10.3390/rs17040586
[P] = value stated in the paper; [ours] = not stated in the parts of the paper we could read, chosen here.
"""
# ----------------------------------------------------------------- stage 1: SNR-based noisy-band removal  [P]
BLOCK_SIZE = 8                 # m x m blocks for the local mean / local standard deviation (LSD)  [ours: m]
CANNY_SIGMA = 1.0              # edge detector; blocks containing an edge pixel are discarded  [ours: sigma]
LSD_BINS = 150                 # LSD values binned into equal intervals; noise = mean LSD of the fullest bin [ours]
KEEP_RULE = "snr_ge_mean"      # bands with SNR below the mean SNR of all bands are removed  [P]
MIN_CANDIDATES_FACTOR = 1.2    # safeguard [ours]: if fewer than 1.2 * K_max bands survive, the highest-SNR
                               # removed bands are added back (only triggers on small multispectral cubes)
RUN_STAGE1 = True              # False = skip stage 1 (ablation)

# ----------------------------------------------------------------- stage 2: Soft Actor-Critic agent
REWARD_BETA = 1000.0           # r_t = beta * (OIF(s_{t+1}) - OIF(s_t))  [P]
ACTOR_LR = 3e-4                # [P]
CRITIC_LR = 3e-3               # [P]
ALPHA_LR = 3e-4                # [P]
GAMMA = 0.99                   # discount  [P]
TAU = 0.005                    # soft target update  [P]
TARGET_ENTROPY = "paper"       # "paper": -(action-space dimension) [P];  or a float
HIDDEN = 256                   # 3 fully connected layers, ReLU after the first two  [P: depth; ours: width]
EPISODES = 300                 # episodes per K (one episode = choosing K bands)  [ours]
WARMUP_STEPS = 1000            # uniformly random (valid) actions before learning starts  [ours]
BATCH_SIZE = 128               # [ours]
BUFFER_SIZE = 100_000          # [ours]
UPDATES_PER_STEP = 1           # [ours]
FINAL_POLICY = "greedy"        # "greedy": roll out argmax of the trained actor;
                               # "best_episode": best-OIF subset met during training  [ours]
SHARE_POLICY_ACROSS_K = False  # True: train once for K_max and take prefixes of the greedy rollout (faster) [ours]
SEED = 42

# quick mode (--quick)
QUICK_EPISODES = 40
QUICK_WARMUP = 200
