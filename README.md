# 🔤 Handwritten Character Recognition

A deep learning project for **handwritten character recognition** using Convolutional Neural Networks (CNN). It recognises **digits** and **letters** out of the box, supports training **alphanumeric** models, and includes a character-segmentation **OCR** pipeline for whole words.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## ✨ Features

- 🔢 **Digits (0–9)** — MNIST, 10 classes — *pre-trained model included (99.3%)*
- 🔤 **Letters (A–Z)** — EMNIST Letters, 26 classes — *pre-trained model included (94.0%)*
- 🔣 **Alphanumeric** — EMNIST Balanced (47) / ByClass (62) — *trainable from one script*
- 📝 **Handwriting OCR** — segment a line of text into characters and recognise each one
- 🎨 **Web Interfaces** — two Gradio apps (single character + full OCR)
- 📓 **Tutorial Notebook** — step-by-step MNIST walkthrough

## 🏗️ Project Structure

```
.
├── model.py              # MNISTNet — digit CNN (3 conv blocks)
├── model_extended.py     # AlphanumericNet — configurable CNN (10/26/47/62 classes)
├── train_extended.py     # Unified training for mnist / letters / balanced / byclass
├── predict_extended.py   # Predictor — loads any trained model (incl. the legacy digit model)
├── data_loader.py        # MNIST / EMNIST data utilities
├── utils.py              # Device, plotting and reporting helpers
├── ocr.py                # Character-segmentation OCR engine
├── app.py                # Web UI — single-character recognition (port 7860)
├── ocr_app.py            # Web UI — handwriting OCR (port 7861)
├── mnist_walkthrough.ipynb  # Tutorial notebook
├── requirements.txt
├── models/               # Trained checkpoints
│   ├── mnist_cnn.pth / mnist_cnn_best.pth        # digits
│   └── letters_model.pth / letters_model_best.pth # letters
├── outputs/              # Training curves & confusion matrices
└── samples/              # Example input image
```

## 🚀 Quick Start

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run a web app

The digit and letter models are already trained and bundled, so you can launch straight away:

```bash
python app.py        # single-character recognition  → http://127.0.0.1:7860
python ocr_app.py    # handwriting OCR               → http://127.0.0.1:7861
```

### 3. (Optional) Train your own model

```bash
python train_extended.py --dataset mnist    --epochs 10   # digits (0–9)
python train_extended.py --dataset letters  --epochs 10   # letters (A–Z)
python train_extended.py --dataset balanced --epochs 15   # 47 alphanumeric classes
python train_extended.py --dataset byclass  --epochs 15   # 62 alphanumeric classes
```

EMNIST/MNIST data is downloaded automatically on first run.

## 📊 Datasets

| Dataset | Classes | Characters | Status |
|---------|---------|------------|--------|
| **MNIST** | 10 | 0–9 | ✅ trained model included |
| **EMNIST Letters** | 26 | A–Z | ✅ trained model included |
| **EMNIST Balanced** | 47 | 0–9, A–Z, some a–z | ⚙️ train with `--dataset balanced` |
| **EMNIST ByClass** | 62 | 0–9, A–Z, a–z | ⚙️ train with `--dataset byclass` |

## 🧠 Model Architecture (`AlphanumericNet`)

```
Input (1, 28, 28)  grayscale
   ▼
Conv(1→32)  + BN + ReLU + MaxPool + Dropout
Conv(32→64) + BN + ReLU + MaxPool + Dropout
Conv(64→128)+ BN + ReLU + MaxPool + Dropout
Conv(128→256)+ BN + ReLU + Dropout
AdaptiveAvgPool(2×2)
FC: 1024 → 512 → 256 → N classes   (N = 10 / 26 / 47 / 62)
```

The bundled digit model uses the lighter 3-conv `MNISTNet` (`model.py`); `predict_extended.py` detects and loads either architecture automatically.

## 📚 Usage (Python API)

```python
from predict_extended import AlphanumericPredictor

predictor = AlphanumericPredictor(dataset_type='letters')

label, index, confidence, probs = predictor.predict("samples/sample_handwriting.png")
print(f"Predicted: {label} ({confidence:.1%})")

for char, conf in predictor.get_top_predictions("samples/sample_handwriting.png", top_k=5):
    print(f"  {char}: {conf:.1%}")
```

### Handwriting OCR

```python
from ocr import HandwritingOCR
from PIL import Image

ocr = HandwritingOCR(model_type='letters')
result = ocr.recognize_text(Image.open("samples/sample_handwriting.png"))
print(result['text'], result['confidence'])
```

## 🔧 Training Options

```bash
python train_extended.py --dataset TYPE --epochs N --batch-size B --lr RATE

#   --dataset    : mnist | letters | balanced | byclass
#   --epochs     : number of training epochs
#   --batch-size : batch size (default 64)
#   --lr         : learning rate (default 0.001)
#   --no-cuda    : force CPU
```

## 📓 Notebook

```bash
jupyter notebook mnist_walkthrough.ipynb
```
