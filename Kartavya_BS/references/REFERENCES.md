# References

Every paper the two implementations and the evaluation protocol rely on. The note under each entry says what
was taken from it. How much was checked:

* **[full]** method details read from the paper itself.
* **[abstract]** only the abstract or publisher page was read; details were not verified.
* **[known]** a standard reference that was not re-read for this package.

## A. The two implemented algorithms

1. **Y. Guo, Q. Wang, B. Hu, X. Qian, H. Ye**, "Two-Stage Unsupervised Hyperspectral Band Selection Based on
   Deep Reinforcement Learning", *Remote Sensing*, vol. 17, no. 4, art. 586, 2025.
   DOI: [10.3390/rs17040586](https://doi.org/10.3390/rs17040586). Open access.
   **[full]** Used for: stage 1 (SNR filter), the MDP (state, action, OIF reward, β = 1000), SAC and its
   hyper-parameters, the evaluation protocol (10 % / 1 % per class, 10 repeats, KNN k = 3, RF 200 trees,
   CV-tuned RBF SVM, OA / AA / Kappa, 30 bands), and the datasets. → `algorithms/drl2s/`, `common/`
   Code: no official repository found.

2. **Y. Zimmer, O. Lindenbaum, O. Glickman**, "Supervised Embedded Methods for Hyperspectral Band Selection"
   (EHBS and CHBS), arXiv:2401.11420 (v3); earlier version: "Embedded Hyperspectral Band Selection with Adaptive
   Optimization for Image Semantic Segmentation". <https://arxiv.org/abs/2401.11420>
   **[abstract]** Used for: the CHBS idea (a Concrete selector layer with Gumbel-softmax, embedded in the task
   model), EHBS (structured l0 / stochastic gates), and the finding that CHBS is strongest when few bands are
   selected. → `algorithms/chbs/`. Official code: not verified.

3. **A. Abid, M. F. Balin, J. Zou**, "Concrete Autoencoders: Differentiable Feature Selection and
   Reconstruction", *ICML* 2019, PMLR 97. arXiv:1901.09346. <https://arxiv.org/abs/1901.09346>
   **[known]** Used for: the Concrete selector layer, the exponential temperature annealing (T0 = 10 →
   T_END = 0.01), the 0.99 mean-max-probability convergence check, and the unsupervised (reconstruction) mode of
   CHBS. Code: <https://github.com/mfbalin/Concrete-Autoencoders>

4. **C. Louizos, M. Welling, D. P. Kingma**, "Learning Sparse Neural Networks through L0 Regularization",
   *ICLR* 2018. arXiv:1712.01312. <https://arxiv.org/abs/1712.01312>
   **[known]** Used for: the hard-concrete gates (β = 2/3, γ = −0.1, ζ = 1.1) and the expected-L0 penalty.
   → `HardConcreteGates`

## B. Building blocks

5. **E. Jang, S. Gu, B. Poole**, "Categorical Reparameterization with Gumbel-Softmax", *ICLR* 2017.
   arXiv:1611.01144. **[known]** The Gumbel-softmax relaxation.
6. **C. J. Maddison, A. Mnih, Y. W. Teh**, "The Concrete Distribution: A Continuous Relaxation of Discrete Random
   Variables", *ICLR* 2017. arXiv:1611.00712. **[known]**
7. **T. Haarnoja, A. Zhou, P. Abbeel, S. Levine**, "Soft Actor-Critic: Off-Policy Maximum Entropy Deep
   Reinforcement Learning with a Stochastic Actor", *ICML* 2018. arXiv:1801.01290. **[known]**
8. **P. Christodoulou**, "Soft Actor-Critic for Discrete Action Settings", arXiv:1910.07207, 2019. **[known]**
   The discrete-action SAC updates and the Q(s, ·) critic form used here.
9. **P. S. Chavez Jr., G. L. Berlin, L. B. Sowers**, "Statistical method for selecting Landsat MSS ratios",
   *Journal of Applied Photographic Engineering*, 8(1), 23–30, 1982. **[known]** The Optimum Index Factor (OIF).
10. **B.-C. Gao**, "An operational method for estimating signal to noise ratios from data acquired with imaging
    spectrometers", *Remote Sensing of Environment*, 43(1), 23–33, 1993. **[known]** The homogeneous-block / LSD
    noise estimate behind stage 1.
11. **J. Canny**, "A Computational Approach to Edge Detection", *IEEE TPAMI*, 8(6), 679–698, 1986. **[known]**

## C. Related band-selection work (context, baselines)

12. **L. Mou, S. Saha, Y. Hua, F. Bovolo, L. Bruzzone, X. X. Zhu**, "Deep Reinforcement Learning for Band
    Selection in Hyperspectral Image Classification", *IEEE TGRS*, vol. 60, art. 5504414, 2022.
    <https://ieeexplore.ieee.org/document/9387453>, arXiv:2103.08741. **[abstract]** The first DRL band selector
    (DQN); a predecessor of reference 1.
13. **H. Sun, J. Ren, H. Zhao, P. Yuen, J. Tschannerl**, "Novel Gumbel-Softmax Trick Enabled Concrete Autoencoder
    With Entropy Constraints for Unsupervised Hyperspectral Band Selection", *IEEE TGRS*, vol. 60, art. 5506413,
    2022. DOI: [10.1109/TGRS.2021.3075663](https://doi.org/10.1109/TGRS.2021.3075663). **[abstract]** The Concrete
    autoencoder applied to hyperspectral band selection.
14. **Y. Cai, X. Liu, Z. Cai**, "BS-Nets: An End-to-End Framework for Band Selection of Hyperspectral Image",
    *IEEE TGRS*, 2020. arXiv:1904.08269. **[known]** The attention-based selector already in the earlier
    Kartavya toolkit (UBS-CNN); the soft-weight method CHBS is contrasted with.
15. **M. Rahman, S. W. Teng, M. Murshed, M. Paul, D. Brennan**, "BSDR: A Data-Efficient Deep Learning-Based
    Hyperspectral Band Selection Algorithm Using Discrete Relaxation", *Sensors*, 24(23), 7771, 2024.
    DOI: [10.3390/s24237771](https://doi.org/10.3390/s24237771). **[abstract]** An alternative differentiable
    selector (see the literature review).

## D. Evaluation protocol

16. **J. Liang, J. Zhou, Y. Qian, L. Wen, X. Bai, Y. Gao**, "On the Sampling Strategy for Evaluation of
    Spectral-Spatial Methods in Hyperspectral Image Classification", *IEEE TGRS*, 55(2), 862–880, 2017.
    **[known]** Why random pixel sampling is optimistic (see `documentation/DATA_PROTOCOL.md`, section 6).
17. "Adaptive Band Selection for Hyperspectral Classification with Spatially Disjoint Evaluation", arXiv:2606.06684,
    2026. <https://arxiv.org/pdf/2606.06684> **[abstract]** Recent work that argues for spatially disjoint
    evaluation of band selection.

## E. Datasets

18. Grupo de Inteligencia Computacional (GIC), UPV/EHU, "Hyperspectral Remote Sensing Scenes" (Indian Pines,
    Pavia University, Salinas, Botswana, with ground truth):
    <https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes>
19. ESA Sentinel-2 MSI Level-2A products (bands B01–B12, B8A), Copernicus Data Space Ecosystem:
    <https://dataspace.copernicus.eu/>

BibTeX for the main entries is in `references.bib`.
