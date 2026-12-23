# RespireAI: chest X-ray disease detection

A web app that looks at a chest X-ray, scores 14 thoracic diseases, and uses Grad-CAM heatmaps to show which regions pushed each score up. You can download a short text report.

> ⚠️ Student project for learning. **Not for clinical use.** Always consult a qualified radiologist.

This was a **team project**, built January to April 2026.

![RespireAI scoring a chest X-ray, with heatmaps for the top three scores](docs/screenshot.png)

*The v1.0 model on an NIH X-ray labelled Effusion and Infiltration. It flags both, and also flags Atelectasis, which is not in the label.*

## Results

**There are no trustworthy scores yet.** The first version was tested unfairly (see below). The evaluation is now fixed, but the model has not been retrained. Scores will be added here after a run of [`notebooks/train_on_kaggle.ipynb`](notebooks/train_on_kaggle.ipynb).

## What was wrong with the first version, and what changed

| Problem in v1.0 | Fix |
| --- | --- |
| Of 10,000 test images, 1,123 were also training images. | The test set is now the official NIH test list, and none of it is used for training. |
| 5,162 test images came from a patient who was also in training, so the model could score well by recognising patients. | Patients are split, not images. The code stops if a patient is in two sets. |
| Decision thresholds were chosen on the same images used for the final score. | Thresholds are chosen on validation patients, then fixed before testing. |
| The sampler gave X-rays with no disease a weight of zero. All 6,877 of them in the training set were never shown to the model. | Training shuffles all images. Only the loss is weighted towards rare diseases. |
| Validation images were randomly flipped and rotated like training images. | Validation uses unchanged images. |

`src/check_old_split.py` recounts the overlap from the NIH CSV by repeating v1.0's random choices.

**The downloadable v1.0 weights still have these problems.** In particular, they can flag a disease on a healthy X-ray.

## How it works

- **Model:** DenseNet-121 pretrained on ImageNet, with a new layer of 14 outputs. One X-ray can have several diseases, so each output is an independent yes or no.
- **Data:** [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC), 112,120 images from 30,805 patients. 10% of the non-test patients are held out for validation.
- **Rare diseases:** weighted loss (`pos_weight`, limited to 1–10), calculated from training patients only.
- **Training in three phases:** the new layer first (epochs 1–4), then the last dense block too (5–9), then the whole network at a low learning rate (10 onwards).
- **Thresholds:** one per disease, chosen for the best F1 on validation patients.
- **Reported scores:** ROC-AUC, F1, precision and recall per disease, a 95% interval for the average ROC-AUC, and how often an X-ray with no finding gets a false alarm.

## Run the app

```
git clone https://github.com/ManPratap/respire-ai.git
cd respire-ai
pip install -r requirements.txt
```

Download `best_model.pth` from the [Releases page](../../releases) into the repo folder, then:

```
cd src
streamlit run app.py
```

For one image without the app: `python predict.py path/to/xray.png`

## Train and test

The easiest way is the [Kaggle notebook](notebooks/train_on_kaggle.ipynb), which uses a free GPU and Kaggle's copy of the dataset. To run it on your own machine, download the [dataset](https://www.kaggle.com/datasets/nih-chest-xrays/data) into `archive/`, then from `src/`:

```
python resize_images.py
python train.py --images ../archive_224
python evaluate.py --images ../archive_224
```

`evaluate.py` writes `results.md`, `results.json` and a new `best_thresholds.json`. Thresholds only fit the weights they were made with, so always replace both files together.

Run the tests with `pip install pytest` and `pytest`. They use small made-up images, so they need no download.

## Limitations

- NIH labels were extracted from radiology reports by software, so some are wrong.
- All images come from one hospital system. Scores may drop on X-rays from elsewhere.
- Scores are not calibrated: 90% does not mean a 90% chance of disease.
- "Highlighted area" and "severity" come from the heatmap. They are not medical measurements.

## Credits

X-rays provided by the NIH Clinical Center. Dataset paper: Wang et al., *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks*, CVPR 2017.
