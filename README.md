# Deepfake Detection System(ResNeXt-50 + LSTM)

A deep learning pipeline for detecting deepfake videos using spatial feature extraction with **ResNeXt-50 (32x4d)** and temporal sequence modeling with an **LSTM** network.

## Repository Structure

```text
├── model_train_3.py        # Complete training & evaluation pipeline
├── Predict_2.py            # End-to-end face extraction & inference script
├── all_data.csv            # Video filename-to-label (REAL / FAKE) mapping
├── requirements.txt        # Python dependencies
├── train_3_result/         # Training/validation accuracy & confusion matrix plots
│   ├── val_acc_3.png
│   ├── conff_mat_3.png
│   └── Screenshot 2024-08-31 054509.png
└── .gitignore
```

## Model Architecture

- **Backbone (CNN):** Pretrained `resnext50_32x4d` (feature map + adaptive average pooling to 2048-dim embeddings per frame)
- **Sequence Model:** 1-layer `LSTM` (`input_size=2048`, `hidden_size=2048`) with mean pooling across frames
- **Classifier:** Dropout (`0.4`) + Linear layer (`2048 -> 2` classes: `FAKE = 0`, `REAL = 1`)
- **Input:** `112 x 112` RGB cropped face frames

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(A CUDA-capable GPU is required for training and FP16 inference.)*

2. **Prepare datasets (for training):**
   Place your cropped face `.mp4` videos in:
   - `FF_Face_only_data/`
   - `Face_only_data/`
   - `Real_Face_only_data/`

   Ensure `all_data.csv` maps each video filename to `REAL` or `FAKE`.

3. **Download trained weights (for inference):**
   Model checkpoints (`checkpoint3.pt`, ~216 MB) exceed GitHub's 100 MB file limit. Place `checkpoint3.pt` at `train_3_result/checkpoint3.pt` (e.g. from Releases or external storage).

## Usage

### Train the Model
```bash
python model_train_3.py
```
- Splits videos 80/20 into train and validation sets.
- Trains for 20 epochs with `Adam` (`lr=1e-5`, `weight_decay=1e-5`) and `CrossEntropyLoss`.
- Saves model weights to `checkpoint3.pt` and plots training/validation loss, accuracy, and confusion matrix.

### Run Inference on Videos
Place input `.mp4` videos in `qwert/` and run:
```bash
python Predict_2.py
```
- Extracts face crops from each frame using `face_recognition` and saves cropped videos to `output/`.
- Runs FP16 (`autocast`) inference using `train_3_result/checkpoint3.pt` and prints `REAL` / `FAKE` predictions with confidence percentages.

## Results

| Validation Accuracy | Confusion Matrix |
| :---: | :---: |
| ![Validation Accuracy](train_3_result/val_acc_3.png) | ![Confusion Matrix](train_3_result/conff_mat_3.png) |

![Training Summary](train_3_result/Screenshot%202024-08-31%20054509.png)
