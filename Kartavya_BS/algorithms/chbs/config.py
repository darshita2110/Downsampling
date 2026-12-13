"""
CHBS family - Concrete / hard-concrete band selector. Settings.

Sources (see references/REFERENCES.md):
  [Z]  Zimmer, Lindenbaum, Glickman - Supervised Embedded Methods for Hyperspectral Band Selection (CHBS, EHBS),
       arXiv:2401.11420
  [A]  Abid, Balin, Zou - Concrete Autoencoders, ICML 2019 (the Concrete selector layer + temperature annealing)
  [L]  Louizos, Welling, Kingma - Learning Sparse Neural Networks through L0 Regularization, ICLR 2018
       (hard-concrete gates)
Values marked [A] are the published defaults of the Concrete autoencoder; [ours] are choices made here because
the exact CHBS hyper-parameters could not be verified from the full text.
"""
MODE = "unsupervised"          # "unsupervised": reconstruct ALL bands from the K selected (Concrete autoencoder)
                               #   -> no labels; directly comparable with the unsupervised DRL method
                               # "supervised": classify the pixel from the K selected bands (CHBS as in [Z]);
                               #   trained on the TRAINING pixels of each random split only (no test leakage)
SELECTOR = "concrete"          # "concrete": K x C Gumbel-softmax selector, exactly K bands  [A], [Z]
                               # "hard_concrete": one stochastic L0 gate per band, top-K gates kept  [L], [Z: EHBS]

# temperature annealing of the Concrete selector: T(t) = T0 * (T_END / T0) ** (t / STEPS)   [A]
T0 = 10.0
T_END = 0.01

# optimisation
STEPS_UNSUPERVISED = 6000      # mini-batch updates per K  [ours]
STEPS_SUPERVISED = 3000        # fewer: the training set is only 10 % of the labelled pixels  [ours]
BATCH_SIZE = 256               # [ours]
LEARNING_RATE = 1e-3           # Adam, decoder / classifier weights  [A]
SELECTOR_LR = 5e-2             # Adam, selector logits / gate parameters [ours]: with 1e-3 the selector was still
                               # near-uniform (mean max prob 0.09) after 6000 steps; 5e-2 reaches > 0.99
CONVERGENCE_TARGET = 0.99      # mean max selection probability expected at the end (Abid et al. use 0.99);
                               # below it a warning is logged and recorded in selected_bands.csv
HIDDEN = [256, 256]            # decoder / classifier hidden layers (LeakyReLU)  [ours]
DROPOUT = 0.1                  # classifier head only  [ours]
MAX_PIXELS_UNSUPERVISED = 60000  # random pixel sample for the autoencoder on very large scenes  [ours]
SEED = 42

# hard-concrete gates [L]
HC_BETA = 2.0 / 3.0
HC_GAMMA = -0.1
HC_ZETA = 1.1
HC_LAMBDA = 1.0                # weight of the penalty (E[number of open gates] - K)^2 / C  [ours]

# quick mode (--quick)
QUICK_STEPS = 1500
LOG_EVERY = 100                # rows of the training history
