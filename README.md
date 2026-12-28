# Quantum Image Classification Using a Variational Quantum Classifier

**A comparative study with classical machine learning — MNIST digit 0 vs digit 1**

**GitHub repository:** https://github.com/khaledwaled29-hue/quantum-image-classification

Student: Khaled Waled (ID 221001603) · Course: Quantum Computing Algorithms · Platform: Python 3, Jupyter, Qiskit

---

## What this project does

1. Takes MNIST handwritten digits (0 and 1), normalises the pixels and reduces each 784-pixel image to **4 PCA features**.
2. Encodes the 4 features into **4 qubits** with angle encoding (one `RY` rotation per qubit).
3. Trains a **Variational Quantum Classifier (VQC)**: `RealAmplitudes` ansatz (12 trainable parameters), parity read-out,
   cross-entropy loss, COBYLA optimiser, 1,024 shots.
4. Trains **logistic regression** and an **RBF SVM** on exactly the same features and split.
5. Compares accuracy, precision, recall, F1, confusion matrices, bootstrap confidence intervals and McNemar tests.
6. Runs **5 controlled experiments**: circuit depth, number of qubits, encoding method, noise model, and class pair.

## Headline results (test set, 200 images)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| VQC (4 qubits) | 0.965 | 0.935 | 1.000 | 0.966 |
| Logistic regression | 1.000 | 1.000 | 1.000 | 1.000 |
| SVM (RBF) | 1.000 | 1.000 | 1.000 | 1.000 |

The VQC works but is beaten by simple classical models on the same features (McNemar p ≈ 0.016). No quantum advantage is
claimed. Full tables are in `results/`, discussion in the notebook and in the report.

## Repository contents

```
quantum-image-classification/
├── quantum_image_classification.ipynb   # main notebook, executed, with all outputs and plots
├── quantum_image_classification.py      # same code as a plain Python script (no notebook needed)
├── data/mnist_10k.npz                   # 10,000 MNIST images (uint8) + labels, used by default
├── results/*.csv                        # every result table written by the notebook
├── report/                              # project report (PDF + Markdown)
├── presentation/                        # presentation slides (PPTX)
├── figures/                             # every plot from the notebook as PNG
├── requirements.txt                     # pinned dependencies
└── README.md                            # this run guide
```

## Installation

Requires **Python 3.10 or newer** (tested on 3.13).

```bash
git clone https://github.com/khaledwaled29-hue/quantum-image-classification.git
cd quantum-image-classification
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Google Colab also works: upload the repository folder (or `!git clone` it), then run `!pip install -r requirements.txt` in the first cell.

## Running

```bash
jupyter notebook quantum_image_classification.ipynb
```

Then **Kernel → Restart & Run All**. Run from the repository root so the relative paths `data/` and `results/` resolve.

Or run the plain script (plots are saved to `figures_script/`):

```bash
python quantum_image_classification.py
```

To execute the notebook headless:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 quantum_image_classification.ipynb
```

## Expected runtime

About **10 minutes** on a 2-core CPU, no GPU needed (each VQC training run takes 40–70 s; there are 12 runs in total).
The main model alone (sections 1–9) takes about 3 minutes.

## Dataset

- **MNIST** handwritten digits — Y. LeCun, C. Cortes, C. J. C. Burges.
- `data/mnist_10k.npz` contains 10,000 MNIST images taken from the open-source
  [`mnist` npm package](https://github.com/cazala/mnist) (MIT licence), stored as 8-bit greyscale so the project runs offline and reproducibly.
- To use the full 70,000-image MNIST from OpenML instead, set `USE_FULL_MNIST = True` in section 3 (needs internet; numbers will change slightly).

## Reproducibility

- Global seed `42` for NumPy, `algorithm_globals`, the data split, PCA, initial VQC weights and the shot sampler.
- Main model repeated with seeds 42, 7 and 2024.
- Versions used: Python 3.13, qiskit 2.6.3, qiskit-machine-learning 0.9.1, qiskit-aer 0.18.4, scikit-learn 1.9.1 (printed in section 2).
- All hyperparameters are in the `CFG` dictionary in section 2.

## References

See section 12 of the notebook and the report's reference list.
