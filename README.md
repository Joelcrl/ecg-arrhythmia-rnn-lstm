# ECG Arrhythmia Classification with RNN and LSTM

Classifying single ECG heartbeats into five arrhythmia classes with a **SimpleRNN** and an **LSTM**, and showing why the LSTM handles long sequences better.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO/blob/main/ECG_Arrhythmia_RNN_LSTM.ipynb)

| Model | Test accuracy | Macro F1 |
| --- | --- | --- |
| SimpleRNN | 89.4% | 0.525 |
| **LSTM** | **93.2%** | **0.743** |

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [References](#references)

---

## 1. Introduction

Recurrent Neural Networks (RNNs) are designed for **sequential data**, where the order of observations matters. At each time step an RNN combines the current input with its previous hidden state, so information from earlier steps is carried forward:

$$h_t = \tanh(W_{xh}\,x_t + W_{hh}\,h_{t-1} + b_h)$$

A plain RNN struggles with long sequences because of the **vanishing gradient problem**: during Backpropagation Through Time (BPTT) the gradient is multiplied by $W_{hh}$ and the tanh derivative at every step, so it shrinks quickly as it travels back. The **Long Short-Term Memory (LSTM)** network adds a cell state $c_t$ and three gates (forget, input, output). Its additive memory update lets the gradient flow back over many steps:

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \qquad h_t = o_t \odot \tanh(c_t)$$

This project applies both models to a real medical problem, ECG heartbeat classification, and compares them on:
- classification performance, especially on rare abnormal beats, and
- how far the gradient reaches back through each heartbeat, to make the vanishing gradient problem visible.

---

## 2. Case Description

**Cardiac arrhythmia** is an irregular heartbeat: the heart beats too early, too late or with an abnormal pattern. Some types are linked to stroke, heart failure and sudden cardiac death. Doctors detect arrhythmia by reading an **electrocardiogram (ECG)**, but a 24-hour recording contains around 100,000 heartbeats and abnormal beats are rare and easy to miss. An automatic classifier can flag suspicious beats so a cardiologist only needs to review those.

**Why a sequence model?** A heartbeat is a time series. Its P wave, QRS complex and T wave appear in a fixed order, and arrhythmia types differ in how the signal's shape evolves over time. Shuffling the time steps would destroy that pattern, so the model must read the signal in order.

**Task:** many-to-one sequence classification.

```
Input  : one heartbeat = 187 time steps (x1, x2, ..., x187)
Output : one of 5 classes (N, S, V, F, Q)
```

---

## 3. Data Description

| Property | Value |
| --- | --- |
| Dataset | [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) (Kachuee et al., 2018) |
| Original source | [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/) (PhysioNet): 48 half-hour recordings from 47 patients |
| Labels | Every beat annotated by at least two cardiologists |
| Files used | `mitbih_train.csv` (87,554 beats), `mitbih_test.csv` (21,892 beats) |
| One row | 187 signal values + 1 label column |
| Pre-processing (by dataset authors) | Resampled to 125 Hz, segmented into single beats, normalized to 0–1, zero-padded to 187 samples |
| Missing values | None |

**Classes** (AAMI EC57 standard):

| Label | Code | Class | Train count | Share |
| --- | --- | --- | --- | --- |
| 0 | N | Normal | 72,471 | 82.8% |
| 1 | S | Supraventricular ectopic | 2,223 | 2.5% |
| 2 | V | Ventricular ectopic | 5,788 | 6.6% |
| 3 | F | Fusion | 641 | 0.7% |
| 4 | Q | Unknown / paced | 6,431 | 7.3% |

![Class distribution](images/class_distribution.png)

The dataset is **highly imbalanced**: a model that always predicts "Normal" would already reach ~83% accuracy. For this reason we report **macro F1** and **per-class recall**, not only accuracy.

![Average shape of each class](images/class_shapes.png)

Each beat starts near its R peak and ends in zero padding. The classes differ in the width and shape of the QRS complex and T wave, which lie in the first part of the 187-step sequence. The model only predicts after reading all 187 steps, so this information has to survive more than 100 recurrent steps.

---

## 4. Performance Analysis

### Experimental setup

Both models share the same architecture and training settings; only the recurrent cell differs.

| Setting | Value |
| --- | --- |
| Architecture | 2 recurrent layers (64 units) → Dense(64, ReLU) → Dropout(0.3) → Dense(5, softmax) |
| Loss / optimizer | Sparse categorical cross-entropy / Adam (lr = 0.001, gradient clipping `clipnorm=1.0`) |
| Imbalance handling | Square-root balanced class weights |
| Batch size / max epochs | 128 / 25, with EarlyStopping (patience 4) and ReduceLROnPlateau |
| Validation | 15% stratified split of the training set |
| Parameters | SimpleRNN 16,965 · LSTM 54,405 |

### Results on the test set (21,892 beats)

| Metric | SimpleRNN | LSTM |
| --- | --- | --- |
| Accuracy | 89.4% | **93.2%** |
| Macro F1 | 0.525 | **0.743** |
| Recall N (Normal) | 0.94 | **0.97** |
| Recall S (Supraventricular) | 0.09 | **0.54** |
| Recall V (Ventricular) | **0.77** | 0.74 |
| Recall F (Fusion) | 0.01 | **0.72** |
| Recall Q (Unknown) | 0.88 | 0.88 |
| Epochs trained / time (CPU) | 21 / 13.3 min | 25 / 49.3 min |

Per-class F1 (LSTM): N 0.964 · S 0.565 · V 0.745 · F 0.531 · Q 0.911.

![Confusion matrices](images/confusion_matrix.png)

### Training behaviour

![Training curves](images/training_curves.png)

The LSTM's validation loss decreased smoothly, while the SimpleRNN's spiked sharply at epoch 7 and settled at a higher level. The LSTM was still improving when it reached the 25-epoch limit.

### Vanishing gradient analysis

To see the vanishing gradient directly, we computed $|\partial L / \partial x_t|$, the gradient of the loss with respect to the input at each time step, for a class-balanced batch of 500 test beats.

![Gradient per time step](images/gradient_analysis.png)

The SimpleRNN's gradient drops to about **1% of its peak at time steps 20–65**, the region that contains the end of the QRS complex and the T wave. The LSTM keeps about **10× more gradient** there and stays above roughly 10% of its peak across the whole beat.

### Key findings

- **The LSTM performed better:** accuracy 93.2% vs 89.4%, macro F1 0.743 vs 0.525. The biggest gains were on rare beats: F recall rose from 1% to 72% and S recall from 9% to 54%.
- **Training was more stable:** the SimpleRNN's validation loss spiked at epoch 7, while the LSTM's decreased smoothly.
- **The vanishing gradient was visible:** the SimpleRNN's gradient fell to about 1% at time steps 20–65, the part of the signal that separates the classes. The LSTM kept about 10× more gradient there, which explains its better results on S and F beats.
- **Limitations:** S beats are still the weakest class (44% are mistaken for normal), and the LSTM was still improving at the 25-epoch limit.

### Sample predictions

![LSTM predictions on test beats](images/sample_predictions.png)

### Possible improvements

- Train longer on a GPU (the LSTM had not converged at 25 epochs).
- Try a Bidirectional LSTM or a 1D-CNN + LSTM hybrid.
- Oversample rare classes (e.g. SMOTE) instead of, or in addition to, class weights.
- Add the interval to neighbouring beats as a feature, since the model currently sees one beat at a time and ignores the heart rhythm.

---

## 5. Coding

### Repository structure

```
.
├── ECG_Arrhythmia_RNN_LSTM.ipynb   # full notebook with all outputs
├── models/
│   └── ecg_lstm.keras              # trained LSTM model
├── images/                         # figures used in this README
├── requirements.txt
└── README.md
```

The dataset is not included because of its size (~500 MB). The notebook downloads it automatically.

### How to run

**Google Colab (recommended)**
1. Click the **Open in Colab** badge at the top, or upload the notebook at [colab.research.google.com](https://colab.research.google.com).
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run all cells. The data is downloaded from Kaggle with `kagglehub`; if that fails, upload `mitbih_train.csv` and `mitbih_test.csv` when prompted.

**Locally**
```bash
pip install -r requirements.txt
jupyter notebook ECG_Arrhythmia_RNN_LSTM.ipynb
```

### Pipeline

| Step | Notebook section | What happens |
| --- | --- | --- |
| 1. Load data | 3 | Download from Kaggle, read the train and test CSV files |
| 2. Explore | 4 | Class distribution, average beat shape per class |
| 3. Preprocess | 5 | Stratified validation split, reshape to `(samples, 187, 1)`, class weights |
| 4. Build models | 6 | SimpleRNN and LSTM with identical structure |
| 5. Train | 7 | BPTT via `model.fit`, early stopping, learning-rate schedule |
| 6. Evaluate | 8 | Accuracy, macro F1, classification report, confusion matrix |
| 7. Gradient analysis | 9 | Input gradient per time step to show the vanishing gradient |
| 8. Inference | 10 | Predict single beats, save the model |

### Key code

**Preprocessing:** reshape to the 3-D input recurrent layers expect, and compute square-root class weights.

```python
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.15, stratify=y_train_full, random_state=42)

X_tr, X_val, X_te = X_tr[..., np.newaxis], X_val[..., np.newaxis], X_test[..., np.newaxis]

counts = np.bincount(y_tr, minlength=5)
class_weight = {i: float(np.sqrt(len(y_tr) / (5 * c))) for i, c in enumerate(counts)}
```

**Model:** the same function builds both models; only the cell type changes.

```python
def build_model(cell="lstm", units=64, n_steps=187, n_classes=5):
    Cell = {"rnn": layers.SimpleRNN, "lstm": layers.LSTM}[cell]
    model = keras.Sequential([
        keras.Input(shape=(n_steps, 1)),
        Cell(units, return_sequences=True),   # outputs h_t for every time step
        Cell(units),                          # outputs only the last hidden state
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
```

**Training:** `model.fit` performs Backpropagation Through Time over all 187 steps.

```python
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
]
history = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=25, batch_size=128,
                    class_weight=class_weight, callbacks=callbacks)
```

**Gradient analysis:** how strongly each time step influences the loss.

```python
def input_gradient_profile(model, X, y):
    x = tf.convert_to_tensor(X)
    with tf.GradientTape() as tape:
        tape.watch(x)
        loss = keras.losses.sparse_categorical_crossentropy(y, model(x, training=False))
    grads = tape.gradient(loss, x)                      # shape (n, 187, 1)
    return tf.reduce_mean(tf.abs(grads), axis=[0, 2]).numpy()
```

**Using the trained model:**

```python
model = keras.models.load_model("models/ecg_lstm.keras")
probs = model.predict(beat.reshape(1, 187, 1))         # beat = array of 187 values
print(["N", "S", "V", "F", "Q"][probs.argmax()], probs.max())
```

### Tech stack

Python · TensorFlow / Keras · NumPy · pandas · scikit-learn · Matplotlib · Google Colab

---

## References

1. M. Kachuee, S. Fazeli, M. Sarrafzadeh. *ECG Heartbeat Classification: A Deep Transferable Representation.* IEEE ICHI, 2018. [arXiv:1805.00794](https://arxiv.org/abs/1805.00794)
2. G. B. Moody, R. G. Mark. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Engineering in Medicine and Biology, 20(3), 2001.
3. S. Hochreiter, J. Schmidhuber. *Long Short-Term Memory.* Neural Computation, 9(8), 1997.
4. Kaggle dataset: <https://www.kaggle.com/datasets/shayanfazeli/heartbeat>
