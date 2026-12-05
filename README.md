# RespireAI — Chest X-Ray Disease Detection

Deep-learning app that looks at a chest X-ray and estimates the probability of 14 thoracic diseases, then shows **where** the model is looking with Grad-CAM heatmaps and produces a downloadable report.

> ⚠️ Student project for learning purposes. **Not for clinical use.** Always consult a qualified radiologist.

![App screenshot](docs/screenshot.png)

## What it does
- Upload a chest X-ray (PNG/JPG) in a Streamlit web app
- Predicts 14 pathologies from the **NIH ChestX-ray14** dataset (Atelectasis, Cardiomegaly, Effusion, Pneumonia, Pneumothorax, Edema, and 8 more)
- Uses a **separate decision threshold per disease**, tuned to maximise F1 (`best_thresholds.json`), instead of one fixed 0.5 cut-off
- Draws **Grad-CAM** heatmaps for the top 3 predictions so you can see which lung regions drove each prediction
- Estimates an "affected area" and severity level from the heatmaps
- Generates a short report you can download as a text file

## How the model was trained (`src/train.py`)
- **Backbone:** DenseNet-121 pretrained on ImageNet, with a new 14-output classifier (multi-label, sigmoid outputs)
- **Data:** a random 15,000-image subset of ChestX-ray14, split 12,750 train / 2,250 validation
- **Class imbalance:** weighted BCE loss (`pos_weight`, clamped 1–10) plus a `WeightedRandomSampler` so rare diseases like Hernia are seen often enough
- **Gradual unfreezing in 3 phases:**
  1. Epochs 1–4: train only the classifier
  2. Epochs 5–9: also unfreeze the last dense block (`denseblock4`, `norm5`)
  3. Epoch 10+: fine-tune the whole network with very low learning rates
- Augmentation (flips, ±10° rotation, brightness/contrast jitter), gradient clipping, `ReduceLROnPlateau`, early stopping after 5 epochs without improvement

## Results
Run `python evaluate.py` to reproduce these.

| Metric (macro, 14 classes) | Value |
| --- | --- |
| ROC-AUC | [fill in] |
| F1 | [fill in] |
| Precision | [fill in] |
| Recall | [fill in] |

## Project structure
```
respire-ai/
├── best_thresholds.json   # per-disease thresholds produced by evaluate.py
├── requirements.txt
└── src/
    ├── app.py             # Streamlit web app
    ├── train.py           # training script
    ├── evaluate.py        # metrics + threshold tuning
    ├── predict.py         # command-line prediction with Grad-CAM
    ├── gradcam.py         # Grad-CAM implementation
    ├── model.py           # DenseNet-121 model definition
    ├── dataset_loader.py  # ChestX-ray14 dataset class
    ├── transforms.py      # image preprocessing
    └── test_dataset.py    # quick dataset sanity check
```

## Run it locally
1. Clone the repo and install dependencies:
   ```
   git clone https://github.com/ManPratap/respire-ai.git
   cd respire-ai
   pip install -r requirements.txt
   ```
2. Download the trained weights `best_model.pth` from the [Releases page](../../releases) and put it in the repo root (it is ~28 MB, so it is not committed to git).
3. Start the app:
   ```
   cd src
   streamlit run app.py
   ```

To retrain, download [NIH ChestX-ray14](https://www.kaggle.com/datasets/nih-chest-xrays/data) into an `archive/` folder in the repo root, then run `python train.py` and `python evaluate.py` from `src/`.

## Limitations and next steps
- The evaluation set (last 10,000 rows of the dataset) can overlap with the random training subset, and the split is by image rather than by patient, so the reported metrics are likely **optimistic**. Next step: a patient-level train/val/test split.
- Thresholds are tuned on the same set they are evaluated on; a separate validation set would give a fairer estimate.
- The "affected area" and severity are a heuristic based on Grad-CAM activation, not a clinical measurement.
- Trained on 15k of the 112k images because of limited GPU time; training on the full dataset should improve rare classes.

## Tech stack
Python · PyTorch · torchvision · scikit-learn · OpenCV · Streamlit · pandas · NumPy

Built Jan–Apr 2026.
