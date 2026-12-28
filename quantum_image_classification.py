"""
Quantum Image Classification Using a Variational Quantum Classifier
A comparative study with classical machine learning (MNIST digit 0 vs digit 1)

GitHub:   https://github.com/khaledwaled29-hue/quantum-image-classification
Student:  Khaled Waled (ID 221001603)
Course:   Quantum Computing Algorithms

This script contains the same code as quantum_image_classification.ipynb.
The notebook also holds the explanations and all saved outputs.

Run from the repository root:
    python quantum_image_classification.py

Full run: about 10 minutes on a 2-core CPU. Results tables are written to
results/ and plots to figures_script/ (set SHOW_PLOTS = True to open them).
"""

import os

SHOW_PLOTS = False
_figure_count = 0


def show_figure(fig=None):
    """Show the current figure, or save it to figures_script/ when SHOW_PLOTS is False."""
    global _figure_count
    _figure_count += 1
    if SHOW_PLOTS:
        plt.show()
        return
    os.makedirs("figures_script", exist_ok=True)
    fig = fig or plt.gcf()
    fig.savefig(f"figures_script/figure_{_figure_count:02d}.png", dpi=110, bbox_inches="tight")
    plt.close("all")



# ----------------------------------------------------------------------
# 2. Environment, versions and seeds
# ----------------------------------------------------------------------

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
print(versions)


# Hyperparameters (all in one place)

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
print(pd.Series(CFG, name="value").to_frame())


# ----------------------------------------------------------------------
# 3. Dataset loading and exploration
# ----------------------------------------------------------------------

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
plt.tight_layout(); show_figure()

fig, axes = plt.subplots(2, 8, figsize=(10, 3))
for r, c in enumerate(CFG["classes"]):
    idx = np.where(y_all == c)[0][:8]
    for k, i in enumerate(idx):
        axes[r, k].imshow(X_all[i].reshape(28, 28), cmap="gray"); axes[r, k].axis("off")
    axes[r, 0].set_title(f"digit {c}", loc="left", fontsize=10)
plt.suptitle("Example images from the two classes"); plt.tight_layout(); show_figure()

fig, axes = plt.subplots(1, 3, figsize=(8, 2.8))
m0 = X_all[y_all == CFG["classes"][0]].mean(0).reshape(28, 28)
m1 = X_all[y_all == CFG["classes"][1]].mean(0).reshape(28, 28)
for ax, img, t in zip(axes, [m0, m1, m1 - m0], ["mean digit 0", "mean digit 1", "difference (1 − 0)"]):
    ax.imshow(img, cmap="gray" if "mean" in t else "coolwarm"); ax.set_title(t); ax.axis("off")
plt.tight_layout(); show_figure()


# ----------------------------------------------------------------------
# 4. Balanced sampling and train/test split
# ----------------------------------------------------------------------

def balanced_split(X, y, classes, n_per_class, test_size, seed):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], n_per_class, replace=False) for c in classes])
    Xs = X[idx].astype(np.float64) / 255.0               # pixel normalisation to [0, 1]
    ys = (y[idx] == classes[1]).astype(int)               # positive class -> 1
    return train_test_split(Xs, ys, test_size=test_size, stratify=ys, random_state=seed)

X_train_px, X_test_px, y_train, y_test = balanced_split(
    X_all, y_all, CFG["classes"], CFG["n_per_class"], CFG["test_size"], SEED)

print(pd.DataFrame({
    "set": ["train", "test"],
    "digit 0 (neg)": [(y_train == 0).sum(), (y_test == 0).sum()],
    "digit 1 (pos)": [(y_train == 1).sum(), (y_test == 1).sum()],
    "total": [len(y_train), len(y_test)],
}))


# ----------------------------------------------------------------------
# 5. Preprocessing and dimensionality reduction
# ----------------------------------------------------------------------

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

pca_full = PCA(n_components=50, random_state=SEED).fit(std.transform(X_train_px))
cum = np.cumsum(pca_full.explained_variance_ratio_)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(range(1, 21), pca_full.explained_variance_ratio_[:20], color="#adb5bd", label="per component")
ax.plot(range(1, 51), cum, color="#d1495b", marker=".", label="cumulative")
ax.axvline(CFG["n_features"], ls="--", color="k", lw=1)
ax.set_xlim(0.5, 30.5); ax.set_xlabel("principal component"); ax.set_ylabel("explained variance ratio")
ax.set_title("PCA explained variance (standardised pixels, training set)"); ax.legend()
plt.tight_layout(); show_figure()

ev = pca.explained_variance_ratio_
print("Explained variance of the 4 kept components:", np.round(ev, 4))
print(f"Total explained variance with 4 components: {ev.sum():.3f}  ->  {1-ev.sum():.1%} of the variance is discarded")
for k in (2, 6, 8, 10, 20, 50):
    print(f"  {k:>2} components: {cum[k-1]:.3f}")

recon = std.inverse_transform(pca.inverse_transform(pca.transform(std.transform(X_test_px[:6]))))
fig, axes = plt.subplots(2, 6, figsize=(9, 3.2))
for k in range(6):
    axes[0, k].imshow(X_test_px[k].reshape(28, 28), cmap="gray"); axes[0, k].axis("off")
    axes[1, k].imshow(recon[k].reshape(28, 28), cmap="gray"); axes[1, k].axis("off")
axes[0, 0].set_title("original", loc="left", fontsize=9); axes[1, 0].set_title("from 4 PCs", loc="left", fontsize=9)
plt.tight_layout(); show_figure()

fig, ax = plt.subplots(figsize=(4.6, 4))
for c, col in [(0, "#00798c"), (1, "#d1495b")]:
    ax.scatter(F_train[y_train == c, 0], F_train[y_train == c, 1], s=14, alpha=.7, c=col, label=f"digit {CFG['classes'][c]}")
ax.set_xlabel("PC1 angle (rad)"); ax.set_ylabel("PC2 angle (rad)"); ax.legend(); ax.set_title("Training data, first two features")
plt.tight_layout(); show_figure()


# ----------------------------------------------------------------------
# 6. Quantum feature encoding: angle encoding
# ----------------------------------------------------------------------

def angle_feature_map(n):
    x = ParameterVector("x", n)
    qc = QuantumCircuit(n, name="AngleEncoding")
    for i in range(n):
        qc.ry(x[i], i)
    return qc

fm = angle_feature_map(CFG["n_features"])
show_figure(fm.draw("mpl", style="iqp"))

# Encode one real training image and inspect the qubit probabilities
sample_state = Statevector.from_instruction(fm.assign_parameters(F_train[0]))
print("Features (rad):", np.round(F_train[0], 3), "| label:", y_train[0])
probs = sample_state.probabilities_dict()
print(pd.Series(probs).sort_values(ascending=False).head(6).round(4).to_frame("probability"))


# ----------------------------------------------------------------------
# 7. Variational quantum classifier (VQC)
# ----------------------------------------------------------------------

def parity(bitstring_int):
    return bin(bitstring_int).count("1") % 2

ansatz = real_amplitudes(CFG["n_features"], reps=CFG["ansatz_reps"])
print("Trainable parameters:", ansatz.num_parameters)
full_circuit = fm.compose(ansatz)
full_circuit.measure_all()
show_figure(full_circuit.draw("mpl", style="iqp", fold=-1))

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

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(range(1, len(loss_hist) + 1), loss_hist, color="#d1495b")
ax.set_xlabel("objective evaluation (COBYLA)"); ax.set_ylabel("cross-entropy loss")
ax.set_title("VQC training convergence (main model)")
plt.tight_layout(); show_figure()


# Seed robustness of the main model

seed_rows = []
for s in (SEED, 7, 2024):
    m, h, t = (vqc, loss_hist, t_vqc) if s == SEED else train_vqc(F_train, y_train, fm, ansatz, CFG["maxiter"], seed=s)
    seed_rows.append({"seed": s, "train acc": m.score(F_train, y_train), "test acc": m.score(F_test, y_test),
                      "final loss": h[-1], "time (s)": round(t, 1)})
seed_df = pd.DataFrame(seed_rows)
print(seed_df.round(4))
print(f"Test accuracy over 3 seeds: {seed_df['test acc'].mean():.3f} ± {seed_df['test acc'].std():.3f}")


# ----------------------------------------------------------------------
# 8. Classical benchmarks
# ----------------------------------------------------------------------

logreg = LogisticRegression(random_state=SEED).fit(F_train, y_train)
svm = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED).fit(F_train, y_train)
n_params = {"VQC": ansatz.num_parameters, "Logistic regression": F_train.shape[1] + 1,
            "SVM (RBF)": f"{svm.n_support_.sum()} support vectors"}
print(n_params)


# ----------------------------------------------------------------------
# 9. Evaluation and comparison
# ----------------------------------------------------------------------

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
print(results.round(4))

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
labels = [f"digit {CFG['classes'][0]}", f"digit {CFG['classes'][1]}"]
for ax, (name, p) in zip(axes, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, p), display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(name)
plt.suptitle("Confusion matrices on the test set (rows = true, columns = predicted)"); plt.tight_layout(); show_figure()

wrong = np.where(preds["VQC (quantum)"] != y_test)[0]
print("VQC misclassified test images:", len(wrong))
if len(wrong):
    k = min(len(wrong), 8)
    fig, axes = plt.subplots(1, k, figsize=(1.4 * k, 1.9), squeeze=False)
    for ax, i in zip(axes[0], wrong[:k]):
        ax.imshow(X_test_px[i].reshape(28, 28), cmap="gray"); ax.axis("off")
        ax.set_title(f"true {CFG['classes'][y_test[i]]}\npred {CFG['classes'][preds['VQC (quantum)'][i]]}", fontsize=8)
    plt.tight_layout(); show_figure()


# Are the differences meaningful?

rng = np.random.default_rng(SEED)
boot_idx = rng.integers(0, len(y_test), (1000, len(y_test)))
ci_rows = []
for name, p in preds.items():
    accs = (p[boot_idx] == y_test[boot_idx]).mean(1)
    ci_rows.append({"model": name, "accuracy": (p == y_test).mean(),
                    "95% CI low": np.percentile(accs, 2.5), "95% CI high": np.percentile(accs, 97.5)})
print(pd.DataFrame(ci_rows).set_index("model").round(4))

def mcnemar(p_a, p_b, y):
    a_right_b_wrong = int(((p_a == y) & (p_b != y)).sum())
    a_wrong_b_right = int(((p_a != y) & (p_b == y)).sum())
    n = a_right_b_wrong + a_wrong_b_right
    p = 1.0 if n == 0 else binomtest(a_right_b_wrong, n, 0.5).pvalue
    return a_right_b_wrong, a_wrong_b_right, p

for other in ("Logistic regression", "SVM (RBF)"):
    b, c, p = mcnemar(preds["VQC (quantum)"], preds[other], y_test)
    print(f"VQC vs {other:<20}: VQC-only correct = {b}, {other}-only correct = {c}, McNemar p = {p:.3f}")


# ----------------------------------------------------------------------
# 10. Controlled experiments
# ----------------------------------------------------------------------

def exp_row(label, model, hist, secs, Ftr, Fte, ytr, yte, **extra):
    yp = model.predict(Fte).astype(int)
    lr = LogisticRegression(random_state=SEED).fit(Ftr, ytr).predict(Fte)
    return {"setting": label, **extra, "train acc": model.score(Ftr, ytr), "test acc": accuracy_score(yte, yp),
            "test F1": f1_score(yte, yp, zero_division=0), "final loss": hist[-1],
            "LogReg test acc": accuracy_score(yte, lr), "time (s)": round(secs, 1)}


# E1: Circuit depth (ansatz repetitions)

e1_rows, e1_hist = [], {}
for reps in (1, 2, 3, 4):
    an = real_amplitudes(4, reps=reps)
    m, h, t = (vqc, loss_hist, t_vqc) if reps == CFG["ansatz_reps"] else train_vqc(F_train, y_train, fm, an, CFG["maxiter"])
    e1_hist[reps] = h
    e1_rows.append(exp_row(f"reps={reps}", m, h, t, F_train, F_test, y_train, y_test,
                           params=an.num_parameters, depth=an.decompose().depth()))
e1 = pd.DataFrame(e1_rows); print(e1.round(4))

fig, ax = plt.subplots(figsize=(7, 3.2))
for reps, h in e1_hist.items():
    ax.plot(h, label=f"reps={reps} ({4*(reps+1)} params)")
ax.set_xlabel("objective evaluation"); ax.set_ylabel("loss"); ax.set_title("E1: loss curves by ansatz depth"); ax.legend()
plt.tight_layout(); show_figure()


# E2: Number of qubits / retained PCA features

e2_rows, e2_hist = [], {}
for nq in (4, 6, 8):
    Ftr, Fte, p_, _ = make_features(X_train_px, X_test_px, nq)
    fmq, anq = angle_feature_map(nq), real_amplitudes(nq, reps=CFG["ansatz_reps"])
    m, h, t = (vqc, loss_hist, t_vqc) if nq == 4 else train_vqc(Ftr, y_train, fmq, anq, CFG["maxiter"])
    e2_hist[nq] = h
    e2_rows.append(exp_row(f"{nq} qubits", m, h, t, Ftr, Fte, y_train, y_test,
                           params=anq.num_parameters, **{"PCA var.": p_.explained_variance_ratio_.sum()}))
e2 = pd.DataFrame(e2_rows); print(e2.round(4))

fig, ax = plt.subplots(figsize=(7, 3.2))
for nq, h in e2_hist.items():
    ax.plot(h, label=f"{nq} qubits")
ax.set_xlabel("objective evaluation"); ax.set_ylabel("loss"); ax.set_title("E2: loss curves by number of qubits"); ax.legend()
plt.tight_layout(); show_figure()


# E3: Feature-encoding method

zz = zz_feature_map(4, reps=2, entanglement="linear")
show_figure(zz.draw("mpl", style="iqp", fold=-1))

m_zz, h_zz, t_zz = train_vqc(F_train, y_train, zz, ansatz, CFG["maxiter"])
e3 = pd.DataFrame([
    exp_row("angle (RY)", vqc, loss_hist, t_vqc, F_train, F_test, y_train, y_test,
            **{"feature-map depth": fm.decompose().depth()}),
    exp_row("ZZFeatureMap reps=2", m_zz, h_zz, t_zz, F_train, F_test, y_train, y_test,
            **{"feature-map depth": zz.decompose().depth()}),
])
print(e3.round(4))
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(loss_hist, label="angle (RY)"); ax.plot(h_zz, label="ZZ feature map")
ax.set_xlabel("objective evaluation"); ax.set_ylabel("loss"); ax.set_title("E3: loss curves by encoding"); ax.legend()
plt.tight_layout(); show_figure()


# E4: Noiseless simulation vs a noise model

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
e4a = pd.DataFrame(e4a_rows); print(e4a.round(4))

s1, pm1 = noisy_sampler(1)
m_noisy, h_noisy, t_noisy = train_vqc(F_train, y_train, fm, ansatz, CFG["maxiter"], sampler=s1, pass_manager=pm1)
yp_noisy = m_noisy.predict(F_test).astype(int)
e4b = pd.DataFrame([
    {"training": "noiseless", "evaluated": "noiseless", "test acc": results.loc["VQC (quantum)", "accuracy"], "final loss": loss_hist[-1]},
    {"training": "noiseless", "evaluated": "noisy λ=1", "test acc": e4a.loc[e4a["noise scale λ"] == 1, "test acc"].item(), "final loss": np.nan},
    {"training": "noisy λ=1", "evaluated": "noisy λ=1", "test acc": accuracy_score(y_test, yp_noisy), "final loss": h_noisy[-1]},
])
print(e4b.round(4))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
axes[0].plot(e4a["noise scale λ"], e4a["test acc"], marker="o", color="#d1495b")
axes[0].set_xlabel("noise scale λ"); axes[0].set_ylabel("test accuracy"); axes[0].set_title("E4a: noiseless-trained VQC under noise")
axes[0].set_ylim(0.4, 1.02)
axes[1].plot(loss_hist, label="trained noiseless"); axes[1].plot(h_noisy, label="trained with noise (λ=1)")
axes[1].set_xlabel("objective evaluation"); axes[1].set_ylabel("loss"); axes[1].set_title("E4b: loss curves"); axes[1].legend()
plt.tight_layout(); show_figure()


# E5: Different class pairs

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
e5 = pd.DataFrame(e5_rows); print(e5.round(4))

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, (pair, cm) in zip(axes, e5_cms.items()):
    ConfusionMatrixDisplay(cm, display_labels=[str(pair[0]), str(pair[1])]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"VQC: {pair[0]} vs {pair[1]}")
plt.tight_layout(); show_figure()


# Summary of all experiments

summary = pd.concat([
    e1.assign(experiment="E1 depth")[["experiment", "setting", "test acc", "LogReg test acc"]],
    e2.assign(experiment="E2 qubits")[["experiment", "setting", "test acc", "LogReg test acc"]],
    e3.assign(experiment="E3 encoding")[["experiment", "setting", "test acc", "LogReg test acc"]],
    e4a.assign(experiment="E4a noise", setting=lambda d: "λ=" + d["noise scale λ"].astype(str))[["experiment", "setting", "test acc"]],
    e5.assign(experiment="E5 class pair")[["experiment", "setting", "test acc", "LogReg test acc"]],
], ignore_index=True)
print(summary.round(4))

# Save every result table for the report
import os
os.makedirs("results", exist_ok=True)
results.round(4).to_csv("results/main_results.csv")
seed_df.round(4).to_csv("results/seed_robustness.csv", index=False)
for name, df in {"e1_depth": e1, "e2_qubits": e2, "e3_encoding": e3, "e4a_noise_eval": e4a,
                 "e4b_noise_train": e4b, "e5_class_pairs": e5, "summary": summary}.items():
    df.round(4).to_csv(f"results/{name}.csv", index=False)
print("Saved:", sorted(os.listdir("results")))
