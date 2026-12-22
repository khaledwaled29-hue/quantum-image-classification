# %% [markdown]
# # Quantum Image Classification Using a Variational Quantum Classifier
# ## A Comparative Study with Classical Machine Learning
#
# **GitHub repository:** https://github.com/khaledwaled29-hue/quantum-image-classification
#
# **Student:** Khaled Waled  
# **Student ID:** 221001603  
# **Course:** Quantum Computing Algorithms
# **Platform:** Python 3 · Jupyter · Qiskit · qiskit-machine-learning · scikit-learn
#
# ---
#
# ### Notebook map
# 1. Problem definition and background
# 2. Environment, versions and seeds
# 3. Dataset loading and exploration
# 4. Balanced sampling and train/test split
# 5. Preprocessing and dimensionality reduction (PCA)
# 6. Quantum feature encoding (angle encoding)
# 7. Variational quantum classifier (VQC): design and training
# 8. Classical benchmarks (logistic regression and SVM)
# 9. Evaluation and comparison
# 10. Controlled experiments
# 11. Limitations, quantum-advantage discussion and conclusions
# 12. References

# %% [markdown]
# ## 1. Problem definition and background
#
# **Task.** Binary image classification on MNIST handwritten digits: **digit 0 vs digit 1**.
# The positive class is **digit 1** (label `1`); digit 0 is the negative class (label `0`).
#
# **Objectives.**
# - Reduce 784-pixel images to a small number of features a quantum circuit can hold.
# - Encode those features into qubits, train a variational quantum classifier, and measure it.
# - Compare it fairly with classical models that see exactly the same features and the same split.
# - Run controlled experiments and interpret the results honestly.
#
# **Key quantum ideas used here.**
#
# | Idea | How it appears in this project |
# |---|---|
# | Qubit and superposition | Each feature rotates one qubit away from $\lvert 0\rangle$ with $R_Y(x)$, putting it in a superposition $\cos\frac{x}{2}\lvert0\rangle+\sin\frac{x}{2}\lvert1\rangle$. |
# | Entanglement | The ansatz uses CNOT gates, so the final state cannot be written qubit by qubit. This lets the model combine features. |
# | Parameterised gates | The ansatz has trainable $R_Y(\theta)$ angles. Training means searching for good $\theta$ values. |
# | Measurement | The circuit is measured many times (shots). The **parity** of each measured bit-string (even or odd number of 1s) votes for class 0 or class 1. |
# | Hybrid loop | A classical optimiser (COBYLA) updates $\theta$ to reduce cross-entropy loss computed from the measured probabilities. |
#
# The pipeline is: **image → normalise → PCA (4 features) → scale to $[0,\pi]$ → angle-encode into 4 qubits → trainable ansatz → measure → parity → class**.

# %% [markdown]
# ## 2. Environment, versions and seeds
If packages are missing, run `pip install -r requirements.txt` in a terminal first (see `README.md`).

# %%
import sys, time, platform, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import sklearn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)
from scipy.stats import binomtest

import qiskit
from qiskit.circuit import QuantumCircuit, ParameterVector
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

import qiskit_aer
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

import qiskit_machine_learning
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.neural_networks import SamplerQNN
from qiskit_machine_learning.utils import algorithm_globals

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

# ---------------- Reproducibility ----------------
SEED = 42
np.random.seed(SEED)
algorithm_globals.random_seed = SEED

versions = pd.DataFrame({
    "package": ["python", "qiskit", "qiskit-machine-learning", "qiskit-aer",
                "scikit-learn", "numpy", "pandas", "matplotlib", "seaborn"],
    "version": [platform.python_version(), qiskit.__version__,
                qiskit_machine_learning.__version__, qiskit_aer.__version__,
                sklearn.__version__, np.__version__, pd.__version__,
                plt.matplotlib.__version__, sns.__version__],
})
versions

# %% [markdown]
# ### Hyperparameters (all in one place)

# %%
CFG = dict(
    classes=(0, 1),          # digit 0 (negative) vs digit 1 (positive)
    n_per_class=200,         # balanced sample: 200 images per class
    test_size=0.5,           # -> 200 train (100/100), 200 test (100/100)
    n_features=4,            # PCA components = qubits
    ansatz_reps=2,           # RealAmplitudes repetitions
    maxiter=100,             # COBYLA iterations
    shots=1024,              # shots per circuit evaluation
    seed=SEED,
)
pd.Series(CFG, name="value").to_frame()

# %% [markdown]
# ## 3. Dataset loading and exploration
#
# **Source.** MNIST handwritten digits (LeCun, Cortes & Burges). To keep the project runnable offline and
# fully reproducible, the repository ships `data/mnist_10k.npz`: 10,000 MNIST images (28×28, 8-bit greyscale)
# taken from the open-source `mnist` npm package (MIT licence), which bundles a subset of the original MNIST set.
#
# Set `USE_FULL_MNIST = True` to download the full 70,000-image MNIST from OpenML instead
# (needs internet; numbers will change slightly because the sampled images differ).

# %%
USE_FULL_MNIST = False

if USE_FULL_MNIST:
    from sklearn.datasets import fetch_openml
    X_all, y_all = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
    X_all = X_all.astype(np.uint8); y_all = y_all.astype(np.uint8)
else:
    d = np.load("data/mnist_10k.npz")
    X_all, y_all = d["X"], d["y"]

print("Images:", X_all.shape, "| pixel range:", X_all.min(), "-", X_all.max())
counts = pd.Series(y_all).value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 2.8))
counts.plot.bar(ax=ax, color=["#d1495b" if i in CFG["classes"] else "#adb5bd" for i in counts.index])
ax.set_xlabel("digit"); ax.set_ylabel("images"); ax.set_title("Images per digit (selected classes highlighted)")
plt.tight_layout(); plt.show()

# %%
fig, axes = plt.subplots(2, 8, figsize=(10, 3))
for r, c in enumerate(CFG["classes"]):
    idx = np.where(y_all == c)[0][:8]
    for k, i in enumerate(idx):
        axes[r, k].imshow(X_all[i].reshape(28, 28), cmap="gray"); axes[r, k].axis("off")
    axes[r, 0].set_title(f"digit {c}", loc="left", fontsize=10)
plt.suptitle("Example images from the two classes"); plt.tight_layout(); plt.show()

# %%
fig, axes = plt.subplots(1, 3, figsize=(8, 2.8))
m0 = X_all[y_all == CFG["classes"][0]].mean(0).reshape(28, 28)
m1 = X_all[y_all == CFG["classes"][1]].mean(0).reshape(28, 28)
for ax, img, t in zip(axes, [m0, m1, m1 - m0], ["mean digit 0", "mean digit 1", "difference (1 − 0)"]):
    ax.imshow(img, cmap="gray" if "mean" in t else "coolwarm"); ax.set_title(t); ax.axis("off")
plt.tight_layout(); plt.show()

# %% [markdown]
# The mean images show the two classes differ mostly in **where ink is**: a ring for 0, a vertical stroke for 1.
# That is a large, low-frequency difference, so we expect a handful of PCA components to capture it well.

# %% [markdown]
# ## 4. Balanced sampling and train/test split
# We draw the same number of images from each class, then split them **stratified 50/50** into train and test.
# The test set is put aside and used only once per model for final scoring: PCA, scaling and all model fitting use the training set only.

# %%
def balanced_split(X, y, classes, n_per_class, test_size, seed):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], n_per_class, replace=False) for c in classes])
    Xs = X[idx].astype(np.float64) / 255.0               # pixel normalisation to [0, 1]
    ys = (y[idx] == classes[1]).astype(int)               # positive class -> 1
    return train_test_split(Xs, ys, test_size=test_size, stratify=ys, random_state=seed)

X_train_px, X_test_px, y_train, y_test = balanced_split(
    X_all, y_all, CFG["classes"], CFG["n_per_class"], CFG["test_size"], SEED)

pd.DataFrame({
    "set": ["train", "test"],
    "digit 0 (neg)": [(y_train == 0).sum(), (y_test == 0).sum()],
    "digit 1 (pos)": [(y_train == 1).sum(), (y_test == 1).sum()],
    "total": [len(y_train), len(y_test)],
})

# %% [markdown]
# ## 5. Preprocessing and dimensionality reduction
# 1. **Normalise** pixels to $[0,1]$ (done above), then **standardise** each pixel (zero mean, unit variance) using training statistics.
# 2. **PCA** to 4 components, fitted on the training set only. 4 components → 4 qubits.
# 3. **Rescale** each component to $[0,\pi]$ (fitted on training data) so it can be used directly as a rotation angle. Test values outside the training range are clipped.

# %%
def make_features(Xtr, Xte, n_components, seed=SEED):
    std = StandardScaler().fit(Xtr)
    pca = PCA(n_components=n_components, random_state=seed).fit(std.transform(Xtr))
    Ztr, Zte = pca.transform(std.transform(Xtr)), pca.transform(std.transform(Xte))
    ang = MinMaxScaler(feature_range=(0, np.pi)).fit(Ztr)
    Ftr = ang.transform(Ztr)
    Fte = np.clip(ang.transform(Zte), 0, np.pi)
    return Ftr, Fte, pca, std

F_train, F_test, pca, std = make_features(X_train_px, X_test_px, CFG["n_features"])
print("Feature matrix (train):", F_train.shape, "| range:", F_train.min().round(3), "-", F_train.max().round(3))

# %%
pca_full = PCA(n_components=50, random_state=SEED).fit(std.transform(X_train_px))
cum = np.cumsum(pca_full.explained_variance_ratio_)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(range(1, 21), pca_full.explained_variance_ratio_[:20], color="#adb5bd", label="per component")
ax.plot(range(1, 51), cum, color="#d1495b", marker=".", label="cumulative")
ax.axvline(CFG["n_features"], ls="--", color="k", lw=1)
ax.set_xlim(0.5, 30.5); ax.set_xlabel("principal component"); ax.set_ylabel("explained variance ratio")
ax.set_title("PCA explained variance (standardised pixels, training set)"); ax.legend()
plt.tight_layout(); plt.show()

ev = pca.explained_variance_ratio_
print("Explained variance of the 4 kept components:", np.round(ev, 4))
print(f"Total explained variance with 4 components: {ev.sum():.3f}  ->  {1-ev.sum():.1%} of the variance is discarded")
for k in (2, 6, 8, 10, 20, 50):
    print(f"  {k:>2} components: {cum[k-1]:.3f}")

# %% [markdown]
# **Information lost.** Four components keep only a minority of the pixel variance (value printed above). The
# reconstructions below show what survives: the coarse shape (ring vs stroke) is kept, while stroke thickness,
# slant and fine detail are lost. For 0-vs-1 that is enough, because the classes differ in coarse shape. For
# similar-looking digits (for example 3 vs 8) this loss matters much more; we test that in Experiment 5.

# %%
recon = std.inverse_transform(pca.inverse_transform(pca.transform(std.transform(X_test_px[:6]))))
fig, axes = plt.subplots(2, 6, figsize=(9, 3.2))
for k in range(6):
    axes[0, k].imshow(X_test_px[k].reshape(28, 28), cmap="gray"); axes[0, k].axis("off")
    axes[1, k].imshow(recon[k].reshape(28, 28), cmap="gray"); axes[1, k].axis("off")
axes[0, 0].set_title("original", loc="left", fontsize=9); axes[1, 0].set_title("from 4 PCs", loc="left", fontsize=9)
plt.tight_layout(); plt.show()

# %%
fig, ax = plt.subplots(figsize=(4.6, 4))
for c, col in [(0, "#00798c"), (1, "#d1495b")]:
    ax.scatter(F_train[y_train == c, 0], F_train[y_train == c, 1], s=14, alpha=.7, c=col, label=f"digit {CFG['classes'][c]}")
ax.set_xlabel("PC1 angle (rad)"); ax.set_ylabel("PC2 angle (rad)"); ax.legend(); ax.set_title("Training data, first two features")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. Quantum feature encoding: angle encoding
# Each scaled feature $x_i\in[0,\pi]$ sets the angle of an $R_Y$ rotation on qubit $i$:
# $$\lvert\psi(\mathbf{x})\rangle=\bigotimes_{i=0}^{3} R_Y(x_i)\lvert0\rangle=\bigotimes_{i=0}^{3}\Big(\cos\tfrac{x_i}{2}\lvert0\rangle+\sin\tfrac{x_i}{2}\lvert1\rangle\Big)$$
# - One feature per qubit, so 4 features need 4 qubits.
# - $x_i=0$ leaves the qubit in $\lvert0\rangle$; $x_i=\pi$ flips it to $\lvert1\rangle$; values in between give superpositions.
# - The range $[0,\pi]$ is used (not $[0,2\pi]$) so different feature values never map to the same state.

# %%
def angle_feature_map(n):
    x = ParameterVector("x", n)
    qc = QuantumCircuit(n, name="AngleEncoding")
    for i in range(n):
        qc.ry(x[i], i)
    return qc

fm = angle_feature_map(CFG["n_features"])
fm.draw("mpl", style="iqp")

# %%
# Encode one real training image and inspect the qubit probabilities
sample_state = Statevector.from_instruction(fm.assign_parameters(F_train[0]))
print("Features (rad):", np.round(F_train[0], 3), "| label:", y_train[0])
probs = sample_state.probabilities_dict()
pd.Series(probs).sort_values(ascending=False).head(6).round(4).to_frame("probability")

# %% [markdown]
# ## 7. Variational quantum classifier (VQC)
#
# | Component | Choice | Reason |
# |---|---|---|
# | Feature map | Angle encoding ($R_Y$ per qubit) | Simple, one qubit per feature, shallow circuit |
# | Ansatz | `RealAmplitudes`, 4 qubits, `reps=2`, reverse-linear CNOT entanglement | Hardware-efficient; real amplitudes suit a real-valued problem |
# | Trainable parameters | 4 × (2 + 1) = **12** $R_Y$ angles | Small enough to train with a gradient-free optimiser |
# | Measurement | All 4 qubits in the Z basis, 1,024 shots | Gives a probability over the 16 bit-strings |
# | Read-out (interpret) | **Parity** of the bit-string: even → class 0, odd → class 1 | Uses every qubit, not just one |
# | Loss | Cross-entropy between predicted class probabilities and one-hot labels | Standard for classification |
# | Optimiser | COBYLA, 100 iterations | Gradient-free, robust to shot noise, few parameters |
# | Simulator | Qiskit `StatevectorSampler` (noiseless, shot-sampled) | Fast and reproducible (seeded) |

# %%
def parity(bitstring_int):
    return bin(bitstring_int).count("1") % 2

ansatz = real_amplitudes(CFG["n_features"], reps=CFG["ansatz_reps"])
print("Trainable parameters:", ansatz.num_parameters)
full_circuit = fm.compose(ansatz)
full_circuit.measure_all()
full_circuit.draw("mpl", style="iqp", fold=-1)

# %%
def train_vqc(F_tr, y_tr, feature_map, ansatz, maxiter=100, seed=SEED, sampler=None, pass_manager=None, verbose=False):
    """Train a VQC and return (model, loss_history, seconds)."""
    rng = np.random.default_rng(seed)
    init = rng.uniform(-np.pi, np.pi, ansatz.num_parameters)
    history = []
    def cb(weights, loss):
        history.append(loss)
        if verbose and len(history) % 20 == 0:
            print(f"  iter {len(history):>3}  loss {loss:.4f}")
    model = VQC(feature_map=feature_map, ansatz=ansatz, loss="cross_entropy",
                optimizer=COBYLA(maxiter=maxiter), initial_point=init, callback=cb,
                sampler=sampler or StatevectorSampler(default_shots=CFG["shots"], seed=seed),
                interpret=parity, output_shape=2, pass_manager=pass_manager)
    t0 = time.time(); model.fit(F_tr, y_tr)
    return model, history, time.time() - t0

vqc, loss_hist, t_vqc = train_vqc(F_train, y_train, fm, ansatz, CFG["maxiter"], verbose=True)
print(f"Training time: {t_vqc:.1f} s | final loss: {loss_hist[-1]:.4f}")

# %%
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(range(1, len(loss_hist) + 1), loss_hist, color="#d1495b")
ax.set_xlabel("objective evaluation (COBYLA)"); ax.set_ylabel("cross-entropy loss")
ax.set_title("VQC training convergence (main model)")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Reading the curve.** COBYLA evaluates the loss once per iteration. The first evaluations explore around the
# random starting point (so the loss jumps), then the loss settles. The small wiggle that remains comes partly from
# **shot noise**: each loss value is estimated from 1,024 samples per image, not computed exactly.

# %% [markdown]
# ### Seed robustness of the main model
# One training run can be lucky or unlucky. We retrain with three different seeds (initial weights and shot sampling)
# and report the mean and spread of test accuracy.

# %%
seed_rows = []
for s in (SEED, 7, 2024):
    m, h, t = (vqc, loss_hist, t_vqc) if s == SEED else train_vqc(F_train, y_train, fm, ansatz, CFG["maxiter"], seed=s)
    seed_rows.append({"seed": s, "train acc": m.score(F_train, y_train), "test acc": m.score(F_test, y_test),
                      "final loss": h[-1], "time (s)": round(t, 1)})
seed_df = pd.DataFrame(seed_rows)
display(seed_df.round(4))
print(f"Test accuracy over 3 seeds: {seed_df['test acc'].mean():.3f} ± {seed_df['test acc'].std():.3f}")

# %% [markdown]
# ## 8. Classical benchmarks
# Both classical models receive **the identical 4 features** (`F_train`, `F_test`) and the identical split. Hyperparameters
# are fixed defaults, so the test set is never used for tuning.

# %%
logreg = LogisticRegression(random_state=SEED).fit(F_train, y_train)
svm = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED).fit(F_train, y_train)
n_params = {"VQC": ansatz.num_parameters, "Logistic regression": F_train.shape[1] + 1,
            "SVM (RBF)": f"{svm.n_support_.sum()} support vectors"}
n_params

# %% [markdown]
# ## 9. Evaluation and comparison
# Metrics use **binary averaging with digit 1 as the positive class** for every model.

# %%
def evaluate(name, y_true, y_pred):
    return {"model": name,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
            "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
            "F1": f1_score(y_true, y_pred, pos_label=1, zero_division=0)}

preds = {"VQC (quantum)": vqc.predict(F_test).astype(int),
         "Logistic regression": logreg.predict(F_test),
         "SVM (RBF)": svm.predict(F_test)}
train_acc = {"VQC (quantum)": vqc.score(F_train, y_train),
             "Logistic regression": logreg.score(F_train, y_train),
             "SVM (RBF)": svm.score(F_train, y_train)}
results = pd.DataFrame([evaluate(k, y_test, v) for k, v in preds.items()]).set_index("model")
results.insert(0, "train accuracy", pd.Series(train_acc))
results.round(4)

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
labels = [f"digit {CFG['classes'][0]}", f"digit {CFG['classes'][1]}"]
for ax, (name, p) in zip(axes, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, p), display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
plt.suptitle("Confusion matrices on the test set (rows = true, columns = predicted)"); plt.tight_layout(); plt.show()

# %%
wrong = np.where(preds["VQC (quantum)"] != y_test)[0]
print("VQC misclassified test images:", len(wrong))
if len(wrong):
    k = min(len(wrong), 8)
    fig, axes = plt.subplots(1, k, figsize=(1.4 * k, 1.9), squeeze=False)
    for ax, i in zip(axes[0], wrong[:k]):
        ax.imshow(X_test_px[i].reshape(28, 28), cmap="gray"); ax.axis("off")
        ax.set_title(f"true {CFG['classes'][y_test[i]]}\npred {CFG['classes'][preds['VQC (quantum)'][i]]}", fontsize=8)
    plt.tight_layout(); plt.show()

# %% [markdown]
# ### Are the differences meaningful?
# With 200 test images, one image is 0.5 percentage points. We check two things:
# - **95 % bootstrap confidence interval** of each model's test accuracy (1,000 resamples of the test set).
# - **Exact McNemar test** between the VQC and each classical model: it looks only at the images where the two models disagree.
#   A p-value above 0.05 means the data cannot tell the two models apart.

# %%
rng = np.random.default_rng(SEED)
boot_idx = rng.integers(0, len(y_test), (1000, len(y_test)))
ci_rows = []
for name, p in preds.items():
    accs = (p[boot_idx] == y_test[boot_idx]).mean(1)
    ci_rows.append({"model": name, "accuracy": (p == y_test).mean(),
                    "95% CI low": np.percentile(accs, 2.5), "95% CI high": np.percentile(accs, 97.5)})
display(pd.DataFrame(ci_rows).set_index("model").round(4))

def mcnemar(p_a, p_b, y):
    a_right_b_wrong = int(((p_a == y) & (p_b != y)).sum())
    a_wrong_b_right = int(((p_a != y) & (p_b == y)).sum())
    n = a_right_b_wrong + a_wrong_b_right
    p = 1.0 if n == 0 else binomtest(a_right_b_wrong, n, 0.5).pvalue
    return a_right_b_wrong, a_wrong_b_right, p

for other in ("Logistic regression", "SVM (RBF)"):
    b, c, p = mcnemar(preds["VQC (quantum)"], preds[other], y_test)
    print(f"VQC vs {other:<20}: VQC-only correct = {b}, {other}-only correct = {c}, McNemar p = {p:.3f}")

# %% [markdown]
# ### Interpretation of the main comparison
# - **Classical models win on this task.** Logistic regression and the RBF SVM classify all 200 test images correctly;
#   the VQC gets 193/200 (96.5 %). Over three seeds the VQC reaches 95.0–98.0 % (mean 96.5 %).
# - **The VQC's errors are one-sided.** Recall for digit 1 is 1.00, but precision is 0.93: all 7 mistakes are
#   **zeros predicted as ones** (false positives). The misclassified images are mostly thin, narrow or
#   slanted zeros, which after PCA lie closer to the "1" cluster. The VQC's decision boundary is shifted towards the 0 class.
# - **The gap is statistically meaningful.** The 7 images the VQC gets wrong are all images the classical models get right,
#   and there is no image the VQC gets right that they get wrong. The exact McNemar test gives p ≈ 0.016 (< 0.05),
#   so on this split the classical models are genuinely better, not just luckier.
# - **Why?** With only 4 features, 0-vs-1 is almost linearly separable, so a 5-parameter logistic regression is enough.
#   The VQC has 12 parameters but is trained by a gradient-free optimiser on shot-noisy loss estimates for only 100 iterations,
#   and its parity read-out forces a particular, non-linear form of decision function. It is close to, but not at, the optimum.

# %% [markdown]
# ## 10. Controlled experiments
# Each experiment changes **one factor** and keeps everything else equal to the main configuration
# (digits 0 vs 1, same 200/200 split, angle encoding, `reps=2`, COBYLA 100 iterations, 1,024 shots, seed 42).
# A logistic-regression baseline is retrained on the same features whenever the features change.
#
# | # | Factor changed | Values |
# |---|---|---|
# | E1 | Circuit depth (ansatz repetitions) | 1, 2, 3, 4 |
# | E2 | Number of qubits / PCA features | 4, 6, 8 |
# | E3 | Feature-encoding method | angle ($R_Y$) vs ZZ feature map |
# | E4 | Noiseless simulation vs noise model | depolarising + read-out noise |
# | E5 | Class pair | 0 vs 1, 4 vs 9, 3 vs 8 |

# %%
def exp_row(label, model, hist, secs, Ftr, Fte, ytr, yte, **extra):
    yp = model.predict(Fte).astype(int)
    lr = LogisticRegression(random_state=SEED).fit(Ftr, ytr).predict(Fte)
    return {"setting": label, **extra, "train acc": model.score(Ftr, ytr), "test acc": accuracy_score(yte, yp),
            "test F1": f1_score(yte, yp, zero_division=0), "final loss": hist[-1],
            "LogReg test acc": accuracy_score(yte, lr), "time (s)": round(secs, 1)}

# %% [markdown]
# ### E1: Circuit depth (ansatz repetitions)

# %%
e1_rows, e1_hist = [], {}
for reps in (1, 2, 3, 4):
    an = real_amplitudes(4, reps=reps)
    m, h, t = (vqc, loss_hist, t_vqc) if reps == CFG["ansatz_reps"] else train_vqc(F_train, y_train, fm, an, CFG["maxiter"])
    e1_hist[reps] = h
    e1_rows.append(exp_row(f"reps={reps}", m, h, t, F_train, F_test, y_train, y_test,
                           params=an.num_parameters, depth=an.decompose().depth()))
e1 = pd.DataFrame(e1_rows); display(e1.round(4))

fig, ax = plt.subplots(figsize=(7, 3.2))
for reps, h in e1_hist.items():
    ax.plot(h, label=f"reps={reps} ({4*(reps+1)} params)")
ax.set_xlabel("objective evaluation"); ax.set_ylabel("loss"); ax.set_title("E1: loss curves by ansatz depth"); ax.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **E1 findings.** Depth 1–3 give almost the same test accuracy (96.0–96.5 %); depth 4 reaches 98.5 %. Lower training loss does not always
# mean higher accuracy (reps=3 has the lowest loss but not the best accuracy), because cross-entropy also rewards confidence on images
# already classified correctly. The 2–5 image improvement at reps=4 is inside the seed-to-seed spread of the main model
# (95.0–98.0 %), so from one seed we **cannot claim deeper is better**; we can say that adding depth up to 20 parameters did not hurt
# within a 100-iteration budget. On hardware each extra repetition adds 3 CNOTs, so the cost of depth would be noise (see E4).

# %% [markdown]
# ### E2: Number of qubits / retained PCA features
# More features keep more image information but need more qubits and more trainable parameters, while the optimiser budget stays fixed at 100 iterations.

# %%
e2_rows, e2_hist = [], {}
for nq in (4, 6, 8):
    Ftr, Fte, p_, _ = make_features(X_train_px, X_test_px, nq)
    fmq, anq = angle_feature_map(nq), real_amplitudes(nq, reps=CFG["ansatz_reps"])
    m, h, t = (vqc, loss_hist, t_vqc) if nq == 4 else train_vqc(Ftr, y_train, fmq, anq, CFG["maxiter"])
    e2_hist[nq] = h
    e2_rows.append(exp_row(f"{nq} qubits", m, h, t, Ftr, Fte, y_train, y_test,
                           params=anq.num_parameters, **{"PCA var.": p_.explained_variance_ratio_.sum()}))
e2 = pd.DataFrame(e2_rows); display(e2.round(4))

fig, ax = plt.subplots(figsize=(7, 3.2))
for nq, h in e2_hist.items():
    ax.plot(h, label=f"{nq} qubits")
ax.set_xlabel("objective evaluation"); ax.set_ylabel("loss"); ax.set_title("E2: loss curves by number of qubits"); ax.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **E2 findings.** Going from 4 to 8 features raises the kept PCA variance from 42.7 % to 57.2 %, but test accuracy does not improve
# (96.5 % → 93.5 % → 96.5 %). Logistic regression is already at 100 % with 4 features, so **missing information is not the bottleneck
# for 0 vs 1; training is**. More qubits mean more parameters (12 → 24) for the same 100 COBYLA iterations, and the 6-qubit run
# simply landed in a worse point. Training time also grows (about 44 s → 70 s), and on a simulator memory grows as $2^n$.

# %% [markdown]
# ### E3: Feature-encoding method
# The **ZZ feature map** (Havlíček et al., 2019) applies Hadamards, then $P(2x_i)$ phases and entangling
# $ZZ$ terms with angles $2(\pi-x_i)(\pi-x_j)$, repeated twice. It is far more expressive than plain angle encoding but also much deeper.

# %%
zz = zz_feature_map(4, reps=2, entanglement="linear")
zz.draw("mpl", style="iqp", fold=-1)

# %%
m_zz, h_zz, t_zz = train_vqc(F_train, y_train, zz, ansatz, CFG["maxiter"])
e3 = pd.DataFrame([
    exp_row("angle (RY)", vqc, loss_hist, t_vqc, F_train, F_test, y_train, y_test,
            **{"feature-map depth": fm.decompose().depth()}),
    exp_row("ZZFeatureMap reps=2", m_zz, h_zz, t_zz, F_train, F_test, y_train, y_test,
            **{"feature-map depth": zz.decompose().depth()}),
])
display(e3.round(4))
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(loss_hist, label="angle (RY)"); ax.plot(h_zz, label="ZZ feature map")
ax.set_xlabel("objective evaluation"); ax.set_ylabel("loss"); ax.set_title("E3: loss curves by encoding"); ax.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **E3 findings.** This is the largest effect in the study. The ZZ feature map drops test accuracy from 96.5 % to **73.5 %**, and training
# accuracy is also low (77 %), so the model is **under-fitting**, not over-fitting. The ZZ map mixes features through products such
# as $(\pi-x_i)(\pi-x_j)$ and is 19 layers deep instead of 1. That makes the encoded states change rapidly with small feature changes,
# so images of the same digit can land far apart in Hilbert space and the shallow 12-parameter ansatz cannot undo it. A more
# "quantum" (more entangling, harder to simulate) encoding is therefore **not automatically better**; it must suit the data.

# %% [markdown]
# ### E4: Noiseless simulation vs a noise model
# Real devices are noisy. We build an Aer noise model with **depolarising errors** on one- and two-qubit gates
# and **read-out errors**, scaled by a factor $\lambda$. At $\lambda=1$: 0.1 % single-qubit, 1 % CNOT and 2 % read-out error,
# which is roughly in the range of current superconducting hardware.
#
# - **E4a:** keep the weights trained without noise and evaluate them under increasing noise.
# - **E4b:** train a new VQC *with* the $\lambda=1$ noise present and compare.

# %%
def noise_model(scale):
    nm = NoiseModel(basis_gates=["rz", "sx", "x", "cx"])
    if scale > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(0.001 * scale, 1), ["rz", "sx", "x"])
        nm.add_all_qubit_quantum_error(depolarizing_error(0.01 * scale, 2), ["cx"])
        p = 0.02 * scale
        nm.add_all_qubit_readout_error(ReadoutError([[1 - p, p], [p, 1 - p]]))
    return nm

def noisy_sampler(scale, seed=SEED):
    nm = noise_model(scale)
    sampler = AerSampler(default_shots=CFG["shots"], seed=seed,
                         options={"backend_options": {"noise_model": nm}})
    pm = generate_preset_pass_manager(optimization_level=1, basis_gates=["rz", "sx", "x", "cx"], seed_transpiler=seed)
    return sampler, pm

def noisy_predict(weights, F, scale):
    sampler, pm = noisy_sampler(scale)
    circ = fm.compose(ansatz)
    qnn = SamplerQNN(circuit=pm.run(circ), input_params=fm.parameters, weight_params=ansatz.parameters,
                     interpret=parity, output_shape=2, sampler=sampler)
    return qnn.forward(F, weights).argmax(1)

trained_w = vqc.weights
e4a_rows = []
for lam in (0, 1, 2, 5, 10):
    yp = noisy_predict(trained_w, F_test, lam)
    e4a_rows.append({"noise scale λ": lam, "CNOT error": 0.01 * lam, "read-out error": 0.02 * lam,
                     "test acc": accuracy_score(y_test, yp), "test F1": f1_score(y_test, yp, zero_division=0)})
e4a = pd.DataFrame(e4a_rows); display(e4a.round(4))

# %%
s1, pm1 = noisy_sampler(1)
m_noisy, h_noisy, t_noisy = train_vqc(F_train, y_train, fm, ansatz, CFG["maxiter"], sampler=s1, pass_manager=pm1)
yp_noisy = m_noisy.predict(F_test).astype(int)
e4b = pd.DataFrame([
    {"training": "noiseless", "evaluated": "noiseless", "test acc": results.loc["VQC (quantum)", "accuracy"], "final loss": loss_hist[-1]},
    {"training": "noiseless", "evaluated": "noisy λ=1", "test acc": e4a.loc[e4a["noise scale λ"] == 1, "test acc"].item(), "final loss": np.nan},
    {"training": "noisy λ=1", "evaluated": "noisy λ=1", "test acc": accuracy_score(y_test, yp_noisy), "final loss": h_noisy[-1]},
])
display(e4b.round(4))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
axes[0].plot(e4a["noise scale λ"], e4a["test acc"], marker="o", color="#d1495b")
axes[0].set_xlabel("noise scale λ"); axes[0].set_ylabel("test accuracy"); axes[0].set_title("E4a: noiseless-trained VQC under noise")
axes[0].set_ylim(0.4, 1.02)
axes[1].plot(loss_hist, label="trained noiseless"); axes[1].plot(h_noisy, label="trained with noise (λ=1)")
axes[1].set_xlabel("objective evaluation"); axes[1].set_ylabel("loss"); axes[1].set_title("E4b: loss curves"); axes[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **E4 findings.**
# - At λ = 0 the Aer sampler gives 95.5 % instead of 96.5 %: the weights are identical, only the random shots differ, so ±1–2 images
#   is the size of **shot noise** alone. Differences of that size elsewhere should not be over-read.
# - The trained classifier is **robust to moderate noise**: up to λ = 5 (5 % CNOT and 10 % read-out error) accuracy stays at 94.5–96 %.
#   The circuit is shallow (6 CNOTs) and most test images sit far from the decision boundary, so noise shrinks the class probabilities
#   towards 0.5 without flipping most decisions.
# - At λ = 10 (10 % CNOT, 20 % read-out error) accuracy **collapses to 77.5 %**: noise now pushes many images across the boundary.
# - Training *with* noise (E4b) reached 94.5 %, slightly below noiseless training, with a higher final loss (0.53 vs 0.41), which
#   is expected because noise flattens the loss landscape. The 2-percentage-point gap is within the seed spread, so the
#   conclusion is that light noise costs little here, not that one approach is clearly better.

# %% [markdown]
# ### E5: Different class pairs
# Digits 0 and 1 look very different. Here we repeat the whole pipeline (new balanced sample, new PCA) for
# harder pairs whose shapes overlap: **4 vs 9** and **3 vs 8**. The positive class is the second digit in each pair.

# %%
e5_rows, e5_cms = [], {}
for pair in [(0, 1), (4, 9), (3, 8)]:
    Xtr, Xte, ytr, yte = balanced_split(X_all, y_all, pair, CFG["n_per_class"], CFG["test_size"], SEED)
    Ftr, Fte, p_, _ = make_features(Xtr, Xte, 4)
    if pair == CFG["classes"]:
        m, h, t = vqc, loss_hist, t_vqc
    else:
        m, h, t = train_vqc(Ftr, ytr, fm, ansatz, CFG["maxiter"])
    e5_rows.append(exp_row(f"{pair[0]} vs {pair[1]}", m, h, t, Ftr, Fte, ytr, yte,
                           **{"PCA var.": p_.explained_variance_ratio_.sum(),
                              "SVM test acc": SVC(random_state=SEED).fit(Ftr, ytr).score(Fte, yte)}))
    e5_cms[pair] = confusion_matrix(yte, m.predict(Fte).astype(int))
e5 = pd.DataFrame(e5_rows); display(e5.round(4))

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, (pair, cm) in zip(axes, e5_cms.items()):
    ConfusionMatrixDisplay(cm, display_labels=[str(pair[0]), str(pair[1])]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"VQC: {pair[0]} vs {pair[1]}")
plt.tight_layout(); plt.show()

# %% [markdown]
# **E5 findings.** On harder pairs **every** model drops, quantum and classical alike: 3 vs 8 → VQC 85.0 %, logistic regression 86.5 %,
# SVM 87.0 %; 4 vs 9 → VQC 67.0 %, logistic regression 69.5 %, SVM 75.0 %. Four PCA components keep only 27–29 % of the variance
# for these pairs (vs 43 % for 0 vs 1), and the strokes that separate a 4 from a 9 (an open vs closed top) are fine details PCA throws
# away. The VQC tracks logistic regression within 1.5–2.5 points and stays below the SVM. **The bottleneck is the 4-feature compression,
# not the type of classifier.**

# %% [markdown]
# ### Summary of all experiments

# %%
summary = pd.concat([
    e1.assign(experiment="E1 depth")[["experiment", "setting", "test acc", "LogReg test acc"]],
    e2.assign(experiment="E2 qubits")[["experiment", "setting", "test acc", "LogReg test acc"]],
    e3.assign(experiment="E3 encoding")[["experiment", "setting", "test acc", "LogReg test acc"]],
    e4a.assign(experiment="E4a noise", setting=lambda d: "λ=" + d["noise scale λ"].astype(str))[["experiment", "setting", "test acc"]],
    e5.assign(experiment="E5 class pair")[["experiment", "setting", "test acc", "LogReg test acc"]],
], ignore_index=True)
summary.round(4)

# %%
# Save every result table for the report
import os
os.makedirs("results", exist_ok=True)
results.round(4).to_csv("results/main_results.csv")
seed_df.round(4).to_csv("results/seed_robustness.csv", index=False)
for name, df in {"e1_depth": e1, "e2_qubits": e2, "e3_encoding": e3, "e4a_noise_eval": e4a,
                 "e4b_noise_train": e4b, "e5_class_pairs": e5, "summary": summary}.items():
    df.round(4).to_csv(f"results/{name}.csv", index=False)
print("Saved:", sorted(os.listdir("results")))

# %% [markdown]
# ## 11. Limitations, quantum advantage and conclusions
#
# **Main result.** On MNIST 0 vs 1 with 4 PCA features, the 4-qubit VQC reaches **96.5 % test accuracy** (F1 0.966;
# 95.0–98.0 % over three seeds). Logistic regression and an RBF SVM on the identical features reach **100 %**, and the exact McNemar
# test (p ≈ 0.016) shows this gap is real on this split. All VQC errors are zeros predicted as ones.
#
# **What the experiments showed**
# | Experiment | Effect on test accuracy | Conclusion |
# |---|---|---|
# | E1 depth (reps 1→4) | 96.0 → 98.5 % | Small gain, within seed spread; depth did not hurt |
# | E2 qubits (4→8) | 96.5 / 93.5 / 96.5 % | More features did not help: training, not information, limits 0 vs 1 |
# | E3 encoding | angle 96.5 % vs ZZ 73.5 % | Deep, highly entangling encoding under-fits; simpler suits this data |
# | E4 noise | stable to λ=5, 77.5 % at λ=10 | Shallow circuit tolerates moderate noise; heavy noise breaks it |
# | E5 class pairs | 3v8: 85 %, 4v9: 67 % | All models drop; 4-feature PCA is the bottleneck |
#
# **Limitations**
# - **Small data.** 200 training and 200 test images; each test image is 0.5 percentage points of accuracy.
# - **Heavy compression.** Four PCA components keep only 42.7 % of the pixel variance (27–29 % for harder pairs). Any classifier is capped by what those 4 numbers contain.
# - **Simulation only.** All runs use classical simulators. The noise model is a simplified approximation of real hardware (no crosstalk, connectivity limits or drift).
# - **Single seed for experiments.** Only the main model was repeated over three seeds; experiment differences of a few images may be chance.
# - **Fixed optimiser budget.** 100 COBYLA iterations for every configuration favours small circuits; larger ones may be under-trained rather than worse.
# - **Data subset.** The default dataset is a 10,000-image subset of MNIST, not the full 70,000.
#
# **Quantum advantage.** This project shows **no quantum advantage**, and none should be expected from it. A 4-qubit circuit is simulated exactly
# on a laptop, so it cannot compute anything a classical computer cannot. In our runs the VQC was less accurate than simple classical models
# on the same features and took about 44 s to train against milliseconds for logistic regression. Higher accuracy in a small experiment would
# not prove advantage either; advantage would require a problem where classical methods provably or empirically fail at scale.
#
# **Future work.** Repeat each experiment over 5–10 seeds; try gradient-based training (parameter-shift) or more iterations;
# try a quantum-kernel SVM; use trainable data re-uploading; and run the best model on real IBM Quantum hardware.

# ## 12. References
# 1. Y. LeCun, C. Cortes, C. J. C. Burges. *The MNIST database of handwritten digits.* http://yann.lecun.com/exdb/mnist/
# 2. C. Rojo (cazala). *mnist* npm package (MIT licence), source of `data/mnist_10k.npz`. https://github.com/cazala/mnist
# 3. V. Havlíček et al. "Supervised learning with quantum-enhanced feature spaces." *Nature* 567, 209–212 (2019).
# 4. M. Schuld, I. Sinayskiy, F. Petruccione. "An introduction to quantum machine learning." *Contemporary Physics* 56(2), 172–185 (2015).
# 5. M. Schuld, A. Bocharov, K. Svore, N. Wiebe. "Circuit-centric quantum classifiers." *Phys. Rev. A* 101, 032308 (2020).
# 6. M. Cerezo et al. "Variational quantum algorithms." *Nature Reviews Physics* 3, 625–644 (2021).
# 7. Qiskit contributors. *Qiskit: An open-source framework for quantum computing* (2023). https://github.com/Qiskit/qiskit
# 8. Qiskit Machine Learning documentation. https://qiskit-community.github.io/qiskit-machine-learning/
# 9. F. Pedregosa et al. "Scikit-learn: Machine learning in Python." *JMLR* 12, 2825–2830 (2011).
# 10. M. J. D. Powell. "A direct search optimization method that models the objective and constraint functions by linear interpolation." (1994) — COBYLA.
# 11. Q. McNemar. "Note on the sampling error of the difference between correlated proportions or percentages." *Psychometrika* 12, 153–157 (1947).
