<h1 align="center">Bayesian Deep Learning Benchmark</h1>

<p align="center">
  <b>A paper study of <i>Evaluating Scalable Bayesian Deep Learning Methods for Robust Computer Vision</i></b><br>
  (Gustafsson, Danelljan &amp; Schön, CVPR Workshops 2020)
</p>

<p align="center">
  <a href="https://arxiv.org/abs/1906.01620">Original paper</a> ·
  <a href="https://github.com/fregu856/evaluating_bdl">Original code</a> ·
  <a href="main.pdf">Our report (PDF)</a>
</p>

<p align="center">
  <img src="assets/regression_prediction_bands.png" alt="Predictive mean and uncertainty bands of HMC and five approximate methods on the sinusoid task" width="100%">
</p>
<p align="center"><sub>Six ways to answer "how sure is the network?" on the paper's toy regression problem. Training data lie between the dashed lines only; HMC (top left) is the reference.</sub></p>

## The paper we study

> F. K. Gustafsson, M. Danelljan and T. B. Schön. **Evaluating Scalable Bayesian Deep Learning Methods for Robust Computer Vision.** *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops*, 2020. [arXiv:1906.01620](https://arxiv.org/abs/1906.01620) · [doi:10.1109/CVPRW50498.2020.00167](https://doi.org/10.1109/CVPRW50498.2020.00167)

**The question.** A network can output a noise level for each input (*aleatoric* uncertainty), but this says nothing about what the model itself does not know (*epistemic* uncertainty). Exact Bayesian inference would, but it does not scale. Which scalable approximation should we use?

**The approach.** The paper compares the two dominant candidates, **Deep Ensembles** and **MC-Dropout**. It first uses toy problems, where Hamiltonian Monte Carlo (HMC) provides a reference posterior. It then moves to depth completion and street-scene segmentation, training on synthetic images and testing on real ones.

**The answer.** Ensembling wins consistently; the authors conclude that it "should be considered the new go-to method" for scalable epistemic uncertainty estimation.

**The key idea.** Both methods are read as sampling from an approximate posterior $q(\theta) \approx p(\theta \mid \mathcal{D})$ and averaging the predictions:

$$\hat p(y \mid x, \mathcal{D}) = \frac{1}{M}\sum_{m=1}^{M} p\big(y \mid x, \theta^{(m)}\big), \qquad \theta^{(m)} \sim q(\theta)$$

They differ in where the samples come from: $M$ independent trainings for an ensemble, $M$ random dropout masks on one network for MC-Dropout.

## What we reproduce, and what we add

| | In the paper | In this repository |
|---|---|---|
| **Toy regression** (Sec. 4.1) | Ensembles, MC-Dropout, SGLD and SGHMC against HMC | **Reproduced** for Ensembles and MC-Dropout; **added** TTA, BatchNorm perturbation and ensemble distillation |
| **Classification** | Toy 2D binary problem | **Replaced** by MNIST, with simple baselines |
| **Real-world vision** (Sec. 4.2–4.3) | KITTI depth completion, Cityscapes segmentation | Not covered (compute budget) |
| **Single-model uncertainty** | – | **Added**: Jacobian score (last-layer Laplace approximation) |
| **Adversarial inputs** | – | **Added**: targeted attack on MNIST |

## 1. Toy regression: does the paper's ranking hold?

[`regression/regression.ipynb`](regression/regression.ipynb)

We use the paper's problem (Eq. 5): 1,000 points drawn on $[-3, 3]$, with evaluation on $[-7, 7]$,

$$y \sim \mathcal{N}\big(\sin x,\ \sigma^2(x)\big), \qquad \sigma(x) = \frac{0.15}{1 + e^{-x}}$$

<p align="center"><img src="assets/regression_dataset.png" alt="Training points between -3 and 3 on a sine curve, with noise increasing with x" width="70%"></p>

As in the paper, two small networks (two hidden layers of 10 units) predict $\mu_\theta(x)$ and $\log\sigma^2_\theta(x)$. The law of total variance then separates the two uncertainties:

$$\mathrm{Var}(y \mid x) \approx \underbrace{\frac{1}{M}\sum_m \sigma^2_{\theta^{(m)}}(x)}_{\text{aleatoric}} + \underbrace{\frac{1}{M}\sum_m \big(\mu_{\theta^{(m)}}(x) - \hat\mu(x)\big)^2}_{\text{epistemic}}$$

### Distance to HMC

<p align="center"><img src="assets/regression_kl_vs_samples.png" alt="KL divergence to HMC against number of samples: Deep Ensembles stay below MC-Dropout on the full grid and on the training interval" width="90%"></p>
<p align="center"><sub>Our counterpart to Figure 5a of the paper. Lines are means over repeated runs, bands are ± 1 standard deviation.</sub></p>

**Yes, the ranking holds.** On average, Deep Ensembles are closer to HMC than MC-Dropout at every $M$ shown. On the full grid the two bands overlap; on the training interval the gap is clear. Beyond $M \approx 32$, extra samples bring little.

| Method | RMSE ↓ | NLL ↓ | KL to HMC ↓ | KL to HMC, full grid ↓ | Test-time passes |
|---|---:|---:|---:|---:|---:|
| HMC (reference) | 0.012 | −5.77 | 0 | 0 | 1,000 |
| **Deep Ensembles** | 0.019 | −5.17 | **0.19** | **0.90** | M |
| Ensemble distillation | 0.020 | −5.15 | 0.22 | 5.70 | **1** |
| TTA | **0.018** | −4.74 | 0.34 | 3.1 × 10⁴ | M |
| MC-Dropout | 0.052 | −3.79 | 0.59 | 1.18 | M |
| BatchNorm perturbation | 0.110 | −3.00 | 0.85 | 1.16 | M |

<sub>Training interval unless stated. KL is KL(HMC ‖ method), at M = 256 for sampling methods. NLL omits additive constants and the factor ½. Bold: best approximate method.</sub>

### Where the added methods break

<p align="center"><img src="assets/regression_uncertainty_decomposition.png" alt="Epistemic, aleatoric and total standard deviation of each method as a function of x" width="100%"></p>

The left panel is the real test: epistemic uncertainty should grow outside the dashed lines.

- **Deep Ensembles and MC-Dropout** pass, on both sides.
- **TTA and BatchNorm perturbation** stay almost flat. They look reasonable near the data but do not signal extrapolation.
- **Distillation** gives near-ensemble quality in one pass on the training interval, but it learns only the total variance. The epistemic part is no longer available, and the match degrades away from the data.

## 2. MNIST: is uncertainty informative on images?

[`classification/classification_study.ipynb`](classification/classification_study.ipynb) · [`classification/classification_comparison.ipynb`](classification/classification_comparison.ipynb)

For classification, epistemic uncertainty is the gap between the entropy of the average prediction and the average entropy of the predictions:

$$\underbrace{H(\hat\pi(x))}_{\text{total}} - \underbrace{\frac{1}{M}\sum_m H\big(\pi_{\theta^{(m)}}(x)\big)}_{\text{aleatoric}} = \text{epistemic}$$

<p align="center"><img src="assets/mnist_epistemic_digits.png" alt="Eight clean digits with the lowest epistemic entropy and eight distorted digits with the highest" width="85%"></p>
<p align="center"><sub>Test digits ranked by a 5-member ensemble. Its members disagree on the digits a human would also hesitate over.</sub></p>

| Method | Accuracy ↑ | NLL ↓ | ECE ↓ |
|---|---:|---:|---:|
| Logistic regression | 0.92 | 0.284 | 0.010 |
| Shallow MLP | 0.98 | 0.070 | 0.004 |
| Deterministic CNN (one conv block) | 0.98 | 0.05 | < 0.005 |
| Dropout CNN, dropout off at test time | 0.990 | 0.030 | 0.005 |
| Deep Ensemble (3 dropout CNNs) | 0.990 | 0.031 | 0.004 |
| MC-Dropout (T = 100) | 0.987 | 0.060 | 0.026 |

<sub>Means over 5 to 10 runs, from the notebook logs. Ensemble members are trained for 2 epochs, the other models for 5.</sub>

On such an easy dataset, neither method beats the single dropout CNN. The value lies in *ranking* the inputs, not in raw accuracy. MC-Dropout is also the least well calibrated of the CNNs here; our implementation keeps BatchNorm in training mode during sampling, which may contribute.

### Can one network do the job of an ensemble?

Ensembles multiply the training cost by $M$. Following the Laplace approach of [Zepf et al. (2023)](https://arxiv.org/abs/2303.13123), we score each input from **one** trained network, using the Jacobian $J(x)$ of the logits with respect to the last-layer weights and a diagonal Fisher estimate $\Lambda$ of the posterior precision:

$$u_J(x) = \mathrm{tr}\big(J(x)\,\Lambda^{-1} J(x)^\top\big)$$

<p align="center"><img src="assets/mnist_jacobian_vs_ensemble.png" alt="Scatter plot of Jacobian score against ensemble epistemic entropy, with errors concentrated at high values of both" width="65%"></p>

The two scores rank the 10,000 test images similarly (Spearman ρ = 0.84), and errors concentrate where both are high. They are not interchangeable at the extreme, though: the 100 most uncertain images of each method overlap with a Jaccard index of only 0.16, rising to 0.60 for the top 2,000.

## 3. Adversarial attack: does uncertainty raise the alarm?

[`attacks/attacks.ipynb`](attacks/attacks.ipynb)

An attacker trains a surrogate CNN with the victim's architecture, then nudges each image towards a wrong class by iterative signed-gradient steps ($\varepsilon = 0.5$ in normalised pixel units).

<p align="center"><img src="assets/adversarial_example.png" alt="A handwritten zero classified as 0, and its perturbed version classified as 1 with 98% confidence" width="70%"></p>

| On 2,000 attacked images | Accuracy | ECE | Total entropy | Epistemic part |
|---|---:|---:|---:|---:|
| Single CNN | 0.44 | 0.41 | – | – |
| MC-Dropout | 0.42 | 0.29 | 1.0 | 0.12 |
| Deep Ensembles | 0.57 | 0.23 | 0.69 | 0.07 |

Ensembles resist better, but neither method is safe. The epistemic part stays small, so it would not flag the attack. Note that this notebook measures disagreement *between independently retrained predictors*, each already averaged over its members or dropout masks; disagreement inside a predictor is counted as aleatoric.

## Differences from the paper's protocol

Our numbers should be compared with the paper's in ranking, not in absolute value.

| | Paper | Here |
|---|---|---|
| KL direction | KL(method ‖ HMC) | KL(HMC ‖ method) |
| Training loss | MAP: Gaussian NLL + prior term | Gaussian NLL only |
| Baselines against HMC | SGLD, SGHMC | TTA, BatchNorm perturbation, distillation |
| Distribution shift | Synthetic → real images | Extrapolation in 1D; adversarial noise on MNIST |

The MNIST and attack figures above come from the logs of the executed notebooks. Some of them differ from the tables in the [report](main.pdf), notably MC-Dropout on MNIST and the accuracy under attack.

## Repository

```
├── main.pdf                              report: theory, proofs, full results
├── regression/regression.ipynb           HMC, ensembles, MC-Dropout, TTA, BN, distillation
├── classification/
│   ├── classification_study.ipynb        entropy decomposition, Jacobian score
│   ├── classification_comparison.ipynb   baselines and calibration
│   └── models.py · train.py · utils.py
├── attacks/
│   ├── attacks.ipynb                     attack and entropy analysis
│   └── attacks.py · methods.py · models.py · train.py
└── assets/                               figures of this README
```

## Running the code

All notebooks are committed **with their outputs**, so they can be read directly on GitHub.

```bash
git clone https://github.com/hubert-ld/bayesian_deep_learning_benchmark.git
cd bayesian_deep_learning_benchmark
pip install torch torchvision numpy scipy pandas matplotlib tqdm pyro-ppl jupyter
```

Start Jupyter from the folder of the notebook you want to run, since the notebooks import local modules. MNIST is downloaded automatically.

| Notebook | Before re-running |
|---|---|
| `classification_study.ipynb`, `attacks.ipynb` | Nothing special; a GPU helps |
| `regression.ipynb` | Needs CUDA. Checkpoints and HMC samples are not in the repository: uncomment the `train_hmc(...)` call (slow) and the sample-loading lines, then evaluate the samples. The last ranking plots also use a `methods` dictionary that is not defined in the notebook |
| `classification_comparison.ipynb` | Needs CUDA. Copy `attacks/methods.py` into `classification/`, and unpack a fourth return value (the entropies) from `deep_ensemble_stats` and `mc_dropout_stats` |

## Citation

Please cite the original paper:

```bibtex
@inproceedings{gustafsson2020evaluating,
  title     = {Evaluating Scalable Bayesian Deep Learning Methods for Robust Computer Vision},
  author    = {Gustafsson, Fredrik K. and Danelljan, Martin and Sch{\"o}n, Thomas B.},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  year      = {2020},
  doi       = {10.1109/CVPRW50498.2020.00167}
}
```

Methods used here: [MC-Dropout](https://arxiv.org/abs/1506.02142) (Gal & Ghahramani, 2016) · [Deep Ensembles](https://arxiv.org/abs/1612.01474) (Lakshminarayanan et al., 2017) · [Laplacian Segmentation Networks](https://arxiv.org/abs/2303.13123) (Zepf et al., 2023).

## Authors

Lucas Jung, Hubert Leroux, Florentin Acker and Al-Hakim Taoufik. Course project, École Polytechnique, March 2026. The project started from the course repository [dataflowr/Project-evaluating-bayesian-deep-learning](https://github.com/dataflowr/Project-evaluating-bayesian-deep-learning).
