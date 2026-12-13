# CHBS family: Concrete / hard-concrete band selector

**Folder:** `algorithms/chbs/` (`config.py`, `implementation.py`, `pipeline.py`, `main.py`)
**Family:** deep learning, differentiable ("embedded") band selection.
**Papers:** Zimmer, Lindenbaum & Glickman (CHBS / EHBS, arXiv:2401.11420); Abid, Balin & Zou, *Concrete
Autoencoders* (ICML 2019); Louizos, Welling & Kingma, *L0 regularization* (ICLR 2018). See
`references/REFERENCES.md`.

## 1. The idea in one paragraph

Choosing K of C bands is a discrete problem: there are C-choose-K subsets, about 1.7·10³⁷ for C = 200 and
K = 30. GA, PSO, ACO and SA search that space and score each subset separately. The Concrete selector instead
makes the choice **a layer of a neural network**. Each of K "selector neurons" holds a probability distribution
over the C bands. During training it outputs a *soft* mixture of bands. A temperature is lowered step by step
until every neuron puts almost all its probability on **one** band. Gradient descent therefore searches the
subsets directly, guided by the loss of the task the bands will be used for.

## 2. The math

Selector neuron k has logits α_k ∈ ℝ^C. With Gumbel noise g ~ Gumbel(0, 1) and temperature T:

```
m_k = softmax((α_k + g) / T)          a "relaxed one-hot" vector over the C bands  (Concrete / Gumbel-softmax)
z_k = m_k · x                         the k-th selected value of pixel x
```

* At high T, m_k is spread over many bands, so exploration is cheap.
* As T → 0, m_k becomes one-hot, so z_k is exactly one original band.
* The schedule is T(t) = T0 · (T_END / T0)^(t / steps), with T0 = 10 and T_END = 0.01 (Abid et al.).
* After training, band_k = argmax α_k. If two neurons chose the same band, the less confident one takes its next
  most probable unused band, so exactly K **different** bands come out. The number of such fixes is saved as
  `duplicate_argmax_resolved`.

What the K selected values are fed into depends on the mode:

| Mode | Head | Loss | Labels |
|---|---|---|---|
| `unsupervised` (default) | MLP decoder K → 256 → 256 → C | MSE between the reconstructed and the true spectrum | none (Concrete autoencoder) |
| `supervised` | MLP classifier K → 256 → 256 → classes | cross-entropy | training pixels of each split (CHBS as in Zimmer et al.) |

`unsupervised` is the default because the DRL method is unsupervised too, which makes the head-to-head
comparison fair. `supervised` is the CHBS paper's setting. In that mode selection is re-run for every random
split on that split's training pixels only, so no test label is ever seen.

### Hard-concrete variant (`SELECTOR = "hard_concrete"`, EHBS-style l0 gates)

Each band gets one stochastic gate with parameter log α_c:

```
s  = sigmoid((log u − log(1−u) + log α_c) / β),   u ~ U(0,1),  β = 2/3
z  = clamp(s · (ζ − γ) + γ, 0, 1),                 γ = −0.1, ζ = 1.1     (exact 0 and 1 are reachable)
E[open gates] = Σ_c sigmoid(log α_c − β log(−γ/ζ))
loss = task loss + λ · (E[open gates] − K)² / C
```

The K gates with the largest log α are kept. This variant is optional, and the main results use the Concrete
selector. In our tests the gates were not pushed to exact 0 / 1 values (see `gate_separation` in the output), so
the ranking matters more than the gate values.

## 3. What is new compared with the methods already in the project

| | PCA / ICA / LDA | GA / PSO / ACO / SA | BS-Net / UBS-CNN | **CHBS / Concrete selector** |
|---|---|---|---|---|
| Output | new combined features | band subset | soft band weights, then top-K | **hard subset of exactly K bands** |
| Search | closed form | random population search, one fitness call per subset | gradient on attention weights | **gradient on the selection itself** |
| Objective | variance / independence / class separation | hand-made fitness | reconstruction | reconstruction **or** the classification task |

The key difference from BS-Net is this. BS-Net learns continuous importance weights and you threshold them
afterwards, so the network was trained on a weighted mix of *all* bands, not on the K you keep. The Concrete
selector is trained to work with **exactly K bands**, so there is no mismatch between training and use.

## 4. Settings (`algorithms/chbs/config.py`)

| Setting | Value | Note |
|---|---|---|
| `MODE` | unsupervised | or supervised |
| `SELECTOR` | concrete | or hard_concrete |
| `T0`, `T_END` | 10, 0.01 | Abid et al. |
| `STEPS_UNSUPERVISED` / `STEPS_SUPERVISED` | 6000 / 3000 | mini-batches of 256 |
| `LEARNING_RATE` / `SELECTOR_LR` | 1e-3 / 5e-2 | see below |
| `HIDDEN` | [256, 256] | LeakyReLU |
| `CONVERGENCE_TARGET` | 0.99 | mean max selection probability |

**Why the selector has its own learning rate.** With 1e-3 for everything, the selector was still almost
uniform after 6000 steps: the mean maximum probability was 0.09, so the "selection" was close to random.
Abid et al. train for hundreds of epochs, and their code doubles the epochs until the mean max probability
reaches 0.99. With 5e-2 on the selector logits it reaches > 0.99 within the same 6000 steps. Every run writes
`converged` and `final_mean_max_prob` to `selection/selected_bands.csv` and logs a warning if 0.99 was not
reached.

## 5. Outputs (`outputs/<dataset>/chbs/`)

* `selection/selected_bands.csv`: K, band indices (0-based), band names, time, final hard-selection loss,
  convergence. `selected_bands_repeat0.json` gives the same information as {K: [bands]}.
* `metrics/metrics_per_run.csv`: one row per K × repeat × classifier (OA, AA, Kappa, SVM C/γ).
* `metrics/metrics_summary.csv`: mean ± std over the repeats.
* `training/training_history.csv`: loss, temperature and mean max probability every 100 steps.
* `graphs/`: OA / AA / Kappa vs K with the all-bands line, training curves, selected bands on the mean spectrum.
* `metrics_report.txt`, `metrics.json`, `run.log`.

## 6. Limitations

* It is still a neural network, so results depend on the seed and the number of steps. Check `converged`.
* The reconstruction objective favours bands that cannot be predicted from the others. A band that is pure
  noise is "unpredictable" too, so on noisy cubes use the `_corrected` versions or the supervised mode.
* One training run is needed for every K. It runs on CPU in about 15–20 s per K for a 145×145×200 cube.

## 7. What was not taken from the CHBS paper

We could not read the full CHBS paper, so its exact network size, number of epochs and learning rate are not
copied. Those values here come from the Concrete-autoencoder paper or are our own choices, and are marked
`[ours]` in `config.py`. The selector layer, the Gumbel-softmax relaxation, the temperature annealing and the
hard-concrete gates follow the cited papers.
