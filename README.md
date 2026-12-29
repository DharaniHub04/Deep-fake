# Deepfake Video Detection (ResNeXt-50 + LSTM)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c?logo=pytorch&logoColor=white)
![Architecture](https://img.shields.io/badge/Architecture-ResNeXt--50%20%2B%20LSTM-6f42c1)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end deep learning pipeline for detecting manipulated (**FAKE**) vs. authentic (**REAL**) face videos by combining **spatial feature extraction** (`ResNeXt-50 32x4d`) with **temporal sequence modeling** (`LSTM`), complete with automated face-crop preprocessing and memory-efficient **FP16 (`autocast`)** GPU inference.

---

## Why Spatiotemporal Modeling?

Single-frame CNN classifiers often miss subtle deepfake artifacts such as **temporal flickering, unnatural blinking, and frame-to-frame boundary jitter**. This project addresses both dimensions:
1. **Spatial Backbone (`ResNeXt-50 32x4d`)**: Extracts a `2048`-dimensional visual representation from each `112 × 112` aligned face crop.
2. **Temporal Head (`LSTM`)**: Processes frame sequences (`hidden_dim=2048`) to learn motion and consistency patterns across time before mean-pooling and classifying (`REAL` vs. `FAKE`).

---

## System Architecture

```mermaid
flowchart LR
    A["Raw Video (.mp4)"] --> B["Face Detection & Crop<br/>(face_recognition / dlib)"]
    B --> C["112×112 RGB Sequence<br/>(ImageNet Normalized)"]
    C --> D["ResNeXt-50 (32×4d)<br/>Conv Backbone"]
    D --> E["AdaptiveAvgPool2d(1)<br/>2048-d Frame Embeddings"]
    E --> F["LSTM<br/>(2048 → 2048)"]
    F --> G["Temporal Mean Pool<br/>+ Dropout(0.4) + Linear(2)"]
    G --> H["Softmax Prediction<br/>REAL / FAKE + Confidence %"]
```

---

## Key Engineering Highlights

- **Multi-Source Dataset Curation**: Unified **2,681** face-cropped video clips across three sources (`FF_Face_only_data`: 1,989, `Face_only_data`: 606, `Real_Face_only_data`: 86) mapped through a single `all_data.csv` label index.
- **Dynamic Batch Padding (`custom_collate_fn`)**: Handles variable-length video frame sequences cleanly inside `PyTorch DataLoader` (`model_train_3.py`) by zero-padding shorter sequences to the batch maximum.
- **Memory-Optimized FP16 Inference (`Predict_2.py`)**: Uses `torch.cuda.amp.autocast()`, `.half()` precision, `torch.no_grad()`, and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to run end-to-end face extraction and sequence inference within GPU VRAM limits.
- **Reproducible Evaluation**: Automated per-epoch validation tracking, confusion matrix generation, and accuracy/loss curve plotting.

---

## Training Configuration & Results

| Hyperparameter | Value |
| :--- | :--- |
| **Backbone** | `resnext50_32x4d` (ImageNet pretrained) |
| **Sequence Model** | 1-layer LSTM (`latent_dim=2048`, `hidden_dim=2048`) |
| **Input Resolution** | `112 × 112` RGB face crops |
| **Sequence Length (Train)** | `10` frames/video (with dynamic batch padding) |
| **Optimizer & LR** | `Adam` (`lr=1e-5`, `weight_decay=1e-5`) |
| **Loss Function** | `CrossEntropyLoss` |
| **Train / Val Split** | `80%` / `20%` (`20` epochs, `batch_size=4`) |

### Observed Performance (20 Epochs)
- **Training Accuracy**: Converges to **~98–99%**
- **Validation Accuracy**: Reaches **~91–92%** on held-out videos

| Training & Validation Accuracy | Validation Confusion Matrix |
| :---: | :---: |
| ![Training and Validation Accuracy](train_3_result/val_acc_3.png) | ![Confusion Matrix](train_3_result/conff_mat_3.png) |

![Training Metrics Summary](train_3_result/Screenshot%202024-08-31%20054509.png)

---

## Repository Structure

```text
├── models/
│   └── deepfake_model.py   # Shared ResNeXt-50 + LSTM Model class
├── datasets/
│   └── video_dataset.py    # Dataset, custom_collate_fn, frame extraction & transforms
├── utils/
│   └── metrics.py          # AverageMeter, accuracy, confusion matrix & training plots
├── model_train_3.py        # Training & validation entrypoint
├── Predict_2.py            # End-to-end face cropping + FP16 GPU/CPU inference CLI
├── all_data.csv            # Master filename-to-label (REAL / FAKE) dataset index
├── requirements.txt        # Python package dependencies
├── LICENSE                 # MIT License
├── .gitignore              # Excludes raw datasets, temp outputs, and >100 MB weights
└── train_3_result/         # Saved evaluation plots
    ├── val_acc_3.png
    ├── conff_mat_3.png
    └── Screenshot 2024-08-31 054509.png
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Requires a CUDA-capable GPU for training and FP16 inference.)*

### 2. Train from Scratch
Place your face-cropped `.mp4` datasets in `FF_Face_only_data/`, `Face_only_data/`, and `Real_Face_only_data/`, then run:
```bash
python model_train_3.py
```
Outputs `checkpoint3.pt` along with accuracy, loss, and confusion matrix plots.

### 3. Run End-to-End Inference
Place `checkpoint3.pt` (~216 MB, hosted separately due to GitHub's 100 MB file limit) at `train_3_result/checkpoint3.pt`, then pass a video file, directory, or glob pattern:
```bash
# Default (reads qwert/*.mp4)
python Predict_2.py

# Custom video or directory
python Predict_2.py --input path/to/video.mp4 --output output --model train_3_result/checkpoint3.pt
```
Crops faces into `output/` and prints `REAL` / `FAKE` predictions with confidence percentages (uses CUDA FP16 automatically when available, with CPU fallback).

---

## Future Roadmap
- Add `argparse` CLI flags for custom input video paths, checkpoint paths, and sequence lengths
- Export trained model to **ONNX / TorchScript** for faster deployment
- Build an interactive **Streamlit / FastAPI** web demo with Grad-CAM spatial explainability overlays
