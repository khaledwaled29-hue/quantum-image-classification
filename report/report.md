# Quantum Image Classification Using a Variational Quantum Classifier

A Comparative Study with Classical Machine Learning

Khaled Waled · ID 221001603 · December 2026

**GitHub repository:** <https://github.com/khaledwaled29-hue/quantum-image-classification>

**Student:** Khaled Waled (ID 221001603) · **Course:** Quantum Computing Algorithms · **Platform:** Python 3, Jupyter, Qiskit 2.6.3, qiskit-machine-learning 0.9.1

## Abstract

A 4-qubit variational quantum classifier (VQC) reached **96.5 % test accuracy** on MNIST digit 0 vs digit 1, against **100 %** for logistic regression and an RBF SVM trained on the same four PCA features. Images were normalised, reduced to 4 principal components (42.7 % of pixel variance) and angle-encoded into 4 qubits; a 12-parameter RealAmplitudes ansatz was trained with COBYLA on cross-entropy loss. An exact McNemar test (p ≈ 0.016) shows the classical models are genuinely better on this split. Five controlled experiments varied circuit depth, qubit count, encoding, hardware noise and class pair. The ZZ feature map cut accuracy to 73.5 %, the circuit tolerated noise up to 5 % CNOT error, and harder digit pairs lowered quantum and classical accuracy alike. No quantum advantage is claimed.

## 1. Introduction and problem definition

The project asks whether a small quantum classifier can sort handwritten digits as well as classical models given the same information. The task is binary classification of MNIST **digit 0 (negative class) vs digit 1 (positive class)**, the standard scope in the project brief.

Objectives:

1. Reduce 784-pixel images to a representation that fits on 4 qubits.
2. Encode the features in a quantum circuit and train a variational quantum classifier.
3. Compare it with classical classifiers on identical features and an identical train/test split.
4. Run controlled experiments, one factor at a time, and interpret them without overclaiming.

## 2. Background: quantum concepts used

| Concept | Role in this project |
| --- | --- |
| Qubit and superposition | Each feature x rotates one qubit with an RY(x) gate into the superposition cos(x/2)\|0⟩ + sin(x/2)\|1⟩. |
| Entanglement | CNOT gates in the ansatz correlate qubits so the model can combine features. |
| Parameterised gates | Trainable RY(θ) angles are the model’s weights. |
| Measurement | Each circuit is sampled 1,024 times; the bit-string probabilities are the model output. |
| Parity read-out | An even number of 1s votes for class 0, odd for class 1, so every qubit contributes. |
| Hybrid loop | A classical optimiser (COBYLA) updates θ to lower cross-entropy loss estimated from the shots. |

A VQC is a hybrid quantum–classical model: the quantum circuit computes class probabilities and a classical optimiser tunes its gate angles (Schuld et al., 2020; Cerezo et al., 2021).

## 3. Dataset and preparation

The study uses 400 MNIST images, 200 per class, split 50/50 into training and test sets with stratification. The source is a 10,000-image subset of MNIST (LeCun et al.) bundled in the open-source `mnist` npm package (MIT licence) and stored in the repository as `data/mnist_10k.npz`, so the notebook runs offline. A flag in the notebook switches to the full 70,000-image MNIST from OpenML.

| Set | Digit 0 | Digit 1 | Total |
| --- | --- | --- | --- |
| Training | 100 | 100 | 200 |
| Test | 100 | 100 | 200 |

Exploration (class counts, sample images and per-class mean images) shows the classes differ mainly in coarse shape: a ring for 0 and a vertical stroke for 1. Pixels are scaled to [0, 1] and then standardised per pixel using training-set statistics only. The test set is used once per model for final scoring and never for fitting or tuning.

## 4. Dimensionality reduction

PCA fitted on the training set reduces each image to **4 components, one per qubit**, which keep **42.7 %** of the pixel variance (22.5 %, 8.5 %, 6.4 % and 5.2 %). The remaining 57.4 % is discarded.

| Components kept | 2 | 4 | 6 | 8 | 10 | 20 | 50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cumulative explained variance | 31.0 % | 42.7 % | 50.8 % | 57.2 % | 61.8 % | 76.7 % | 91.8 % |

Reconstructions from 4 components keep the ring-versus-stroke outline but lose stroke thickness, slant and fine detail. That is enough to separate 0 from 1, but not to separate digits that share an outline, as Experiment 5 shows. Each component is finally rescaled to [0, π] (fitted on training data, test values clipped) so it can serve directly as a rotation angle; using [0, π] rather than [0, 2π] keeps distinct values from mapping to the same quantum state.

## 5. Quantum encoding and VQC model

The classifier is a 4-qubit VQC built with `qiskit_machine_learning.algorithms.VQC`. The encoded state of an image with features x0…x3 is:

```math
|\psi(\mathbf{x})\rangle = \bigotimes_{i=0}^{3} R_Y(x_i)\,|0\rangle = \bigotimes_{i=0}^{3}\left(\cos\tfrac{x_i}{2}|0\rangle + \sin\tfrac{x_i}{2}|1\rangle\right)
```

| Component | Choice |
| --- | --- |
| Feature map | Angle encoding: one RY(x\_i) per qubit, depth 1 |
| Ansatz | RealAmplitudes, reps = 2, reverse-linear CNOT entanglement (6 CNOTs) |
| Trainable parameters | 12 RY angles, initialised uniformly in [−π, π] with seed 42 |
| Measurement | All 4 qubits in the Z basis, 1,024 shots per image |
| Read-out | Parity of the measured bit-string (even → 0, odd → 1) |
| Loss | Cross-entropy |
| Optimiser | COBYLA, 100 iterations (gradient-free, tolerant of shot noise) |
| Simulator | Qiskit StatevectorSampler (noiseless, seeded shot sampling) |

![Full VQC circuit: RY angle encoding of four features, RealAmplitudes ansatz with 12 trainable RY angles and 6 CNOTs, then measurement of all 4 qubits](../figures/08_vqc_circuit.png)

*Figure 1. Full 4-qubit VQC circuit: angle encoding, RealAmplitudes ansatz (reps = 2) and measurement.*

Training took about 44 s on a 2-core CPU. The loss fell from about 1.1 in the first, exploratory evaluations to 0.41 after 100, flattening after roughly 60 evaluations; the remaining wiggle is shot noise. Seeds, package versions and all hyperparameters are fixed in the notebook for reproducibility, and a re-run reproduced every number exactly.

![VQC training loss falling from about 1.1 to 0.41 over 100 COBYLA evaluations](../figures/09_training_loss.png)

*Figure 2. Cross-entropy loss per COBYLA evaluation for the main model.*

To check that one run was not lucky, the main model was retrained with seeds 42, 7 and 2024: test accuracy was 96.5 %, 98.0 % and 95.0 % (mean 96.5 % ± 1.5).

## 6. Classical baselines

Two classical models were trained on **exactly the same four [0, π] features and the same split**: logistic regression (5 parameters) and an SVM with an RBF kernel (C = 1, gamma = “scale”; 22 support vectors). Both use fixed scikit-learn defaults, so no tuning touched the test set.

## 7. Results and comparison

The classical models classified all 200 test images correctly; the VQC classified 193. Metrics use binary averaging with **digit 1 as the positive class**.

| Model | Train acc. | Test acc. | 95 % CI (bootstrap) | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| VQC (4 qubits) | 0.970 | 0.965 | 0.935 – 0.990 | 0.935 | 1.000 | 0.966 |
| Logistic regression | 0.995 | 1.000 | 1.000 – 1.000 | 1.000 | 1.000 | 1.000 |
| SVM (RBF) | 0.995 | 1.000 | 1.000 – 1.000 | 1.000 | 1.000 | 1.000 |

![Confusion matrices: VQC 93/7/0/100, logistic regression and SVM 100/0/0/100](../figures/10_confusion_matrices.png)

*Figure 3. Test-set confusion matrices (rows = true class, columns = predicted).*

**Error analysis.** All 7 VQC errors are zeros predicted as ones (false positives), so recall is perfect and precision is 0.935. The misclassified zeros are narrow, elongated or strongly slanted, which after PCA places them near the “1” cluster; the VQC’s decision boundary sits slightly too far toward class 0.

![The seven zeros the VQC labelled as ones, all narrow or slanted](../figures/11_misclassified.png)

*Figure 4. The 7 test images the VQC misclassified.*

**Is the gap meaningful?** Yes, on this split. The exact McNemar test compares only the images on which two models disagree: the classical models were right on all 7 VQC errors, and the VQC was right on no image they missed (p ≈ 0.016 for both comparisons). With 4 features the task is almost linearly separable, so a 5-parameter logistic regression suffices, while the VQC is limited by gradient-free training on noisy shot estimates and by the fixed form its parity read-out imposes.

## 8. Controlled experiments

Each experiment changes one factor and keeps the rest of the main configuration (0 vs 1, same split, angle encoding, reps = 2, COBYLA 100 iterations, 1,024 shots, seed 42). Logistic regression is retrained whenever the features change. Shot noise alone moves accuracy by about ±1–2 images, and the seed spread of the main model is 95.0–98.0 %, so smaller differences are not treated as real.

| Experiment | Setting | VQC test acc. | LogReg test acc. |
| --- | --- | --- | --- |
| E1 depth | reps = 1 (8 params) | 0.960 | 1.000 |
| E1 depth | reps = 2 (12 params) | 0.965 | 1.000 |
| E1 depth | reps = 3 (16 params) | 0.960 | 1.000 |
| E1 depth | reps = 4 (20 params) | 0.985 | 1.000 |
| E2 qubits | 4 qubits (42.7 % var.) | 0.965 | 1.000 |
| E2 qubits | 6 qubits (50.8 % var.) | 0.935 | 1.000 |
| E2 qubits | 8 qubits (57.2 % var.) | 0.965 | 1.000 |
| E3 encoding | Angle RY, depth 1 | 0.965 | 1.000 |
| E3 encoding | ZZFeatureMap reps = 2, depth 19 | 0.735 | 1.000 |
| E4 noise | λ = 0 / 1 / 2 / 5 / 10 | 0.955 / 0.960 / 0.945 / 0.960 / 0.775 | — |
| E4 noise | Trained with noise λ = 1 | 0.945 | — |
| E5 class pair | 0 vs 1 | 0.965 | 1.000 (SVM 1.000) |
| E5 class pair | 3 vs 8 | 0.850 | 0.865 (SVM 0.870) |
| E5 class pair | 4 vs 9 | 0.670 | 0.695 (SVM 0.750) |

**E1 — circuit depth.** Depths 1–3 give 96.0–96.5 % and depth 4 gives 98.5 %. That gain is within the seed spread, so the defensible claim is only that extra depth did not hurt within a 100-iteration budget. Lowest loss (reps = 3, 0.30) did not give the best accuracy, because cross-entropy also rewards confidence on images already correct.

**E2 — number of qubits.** Raising features from 4 to 8 kept 14.5 more points of variance but did not raise accuracy (96.5 → 93.5 → 96.5 %). Logistic regression already reaches 100 % with 4 features, so information is not the bottleneck for 0 vs 1; training is. More qubits doubled the parameters (12 → 24) for the same budget and raised training time from about 44 s to 70 s.

**E3 — encoding.** The ZZ feature map (Havlíček et al., 2019) was the largest effect: 73.5 % test and 77 % training accuracy, so the model under-fits. Its products of features and 19-layer depth make the encoded state change quickly with small feature changes, scattering same-digit images across the state space where a 12-parameter ansatz cannot regroup them. A more entangling encoding is not automatically better.

**E4 — noise.** An Aer noise model applied depolarising error (0.1 % × λ on 1-qubit gates, 1 % × λ on CNOTs) and read-out error (2 % × λ). The noiselessly trained weights held 94.5–96 % up to λ = 5 and collapsed to 77.5 % at λ = 10. The shallow 6-CNOT circuit and large margins let moderate noise shrink probabilities toward 0.5 without flipping most decisions. Training under λ = 1 noise gave 94.5 % with a higher final loss (0.53 vs 0.41), a difference inside the seed spread.

![Left: accuracy stays near 0.95 up to noise scale 5 and drops to 0.775 at 10. Right: loss curves, noisy training ends higher at 0.53](../figures/16_e4_noise.png)

*Figure 5. E4a: noiselessly trained VQC evaluated under increasing noise. E4b: loss when training without and with noise.*

**E5 — class pairs.** Harder pairs lowered every model. For 3 vs 8 and 4 vs 9, four components keep only 26.8 % and 28.6 % of variance, and the details that separate the digits (open versus closed tops, extra loops) are discarded. The VQC stays within 1.5–2.5 points of logistic regression and below the SVM: the compression, not the type of classifier, limits accuracy.

## 9. Limitations and quantum advantage

- **Small data:** 200 training and 200 test images; one test image is 0.5 percentage points.
- **Heavy compression:** 4 components keep 42.7 % of variance for 0 vs 1 and under 29 % for harder pairs, capping every classifier.
- **Simulation only:** the noise model omits crosstalk, device connectivity and drift.
- **One seed per experiment:** only the main model was repeated (3 seeds), so small experiment differences may be chance.
- **Fixed budget:** 100 COBYLA iterations for every configuration may under-train larger circuits.
- **Data subset:** a 10,000-image MNIST subset, not the full 70,000.

**No quantum advantage is shown or claimed.** A 4-qubit circuit is simulated exactly on a laptop, so it cannot compute anything beyond classical reach. Here the VQC was less accurate than logistic regression on the same features and took about 44 s to train versus milliseconds. Even a higher VQC score on 200 images would not prove advantage; that would need a problem where classical methods fail at scale.

## 10. Conclusion

A working 4-qubit VQC classified MNIST 0 vs 1 at 96.5 % test accuracy (95.0–98.0 % across seeds), below the 100 % of simple classical models on identical features. The experiments show that encoding choice matters most (ZZ map: 73.5 %), that the shallow circuit tolerates realistic noise, and that feature compression, not the classifier type, limits accuracy on harder digit pairs.

Future work: repeat each experiment over 5–10 seeds, train with parameter-shift gradients or more iterations, compare a quantum-kernel SVM, try data re-uploading, and run the best model on IBM Quantum hardware.

## References

1. Y. LeCun, C. Cortes, C. J. C. Burges. *The MNIST database of handwritten digits.* <http://yann.lecun.com/exdb/mnist/>
2. cazala. *mnist* npm package (MIT licence), source of `data/mnist_10k.npz`. <https://github.com/cazala/mnist>
3. V. Havlíček et al. “Supervised learning with quantum-enhanced feature spaces.” *Nature* 567, 209–212 (2019).
4. M. Schuld, I. Sinayskiy, F. Petruccione. “An introduction to quantum machine learning.” *Contemporary Physics* 56(2), 172–185 (2015).
5. M. Schuld, A. Bocharov, K. Svore, N. Wiebe. “Circuit-centric quantum classifiers.” *Physical Review A* 101, 032308 (2020).
6. M. Cerezo et al. “Variational quantum algorithms.” *Nature Reviews Physics* 3, 625–644 (2021).
7. Qiskit contributors. *Qiskit: An open-source framework for quantum computing.* <https://github.com/Qiskit/qiskit>
8. Qiskit Machine Learning documentation. <https://qiskit-community.github.io/qiskit-machine-learning/>
9. F. Pedregosa et al. “Scikit-learn: Machine learning in Python.” *JMLR* 12, 2825–2830 (2011).
10. M. J. D. Powell. “A direct search optimization method that models the objective and constraint functions by linear interpolation.” *Advances in Optimization and Numerical Analysis*, 51–67 (1994).
11. Q. McNemar. “Note on the sampling error of the difference between correlated proportions or percentages.” *Psychometrika* 12, 153–157 (1947).
