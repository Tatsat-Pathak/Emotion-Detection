# Real-Time Emotion Detection

Facial emotion recognition from a webcam or uploaded images. It sorts faces into 7 classes: angry, disgust, fear, happy, neutral, sad and surprise. It combines two models in a weighted ensemble: **DeepFace** (pretrained) and an **EfficientNetB0** fine-tuned on FER-2013. The whole system runs on CPU, with a live OpenCV webcam mode and a Streamlit app.

## Results (FER-2013)

| Model | Test set | Accuracy | Macro F1 |
|---|---|---|---|
| MobileNetV2, transfer learning (first attempt) | FER-2013 test | 0.514 | – |
| DeepFace (pretrained) | 1,311-image sample (200 per class; all 111 disgust) | 0.54 | 0.55 |
| EfficientNetB0, fine-tuned | full test set, 7,178 images | 0.58 | 0.54 |
| **Ensemble: 0.4 × DeepFace + 0.6 × EfficientNetB0** | 1,311-image sample | **0.59** | **0.60** |

For context, human accuracy on FER-2013 is around 65%. The dataset has noisy labels and only 436 disgust training images, compared with 7,215 for happy. Happy (F1 0.74) and surprise (0.77) are recognised best. Fear and sad are the hardest, because their facial expressions overlap.

| Ensemble confusion matrix (1,311-image sample) | EfficientNetB0 training: frozen backbone, then fine-tuning |
|---|---|
| ![Ensemble confusion matrix](results/ensemble_confusion_matrix.png) | ![EfficientNetB0 training curves](results/efficientnet_training_curves.png) |

![FER-2013 class distribution](results/class_distribution.png)

Full classification reports for each model are in `results/`.

## Architecture

```mermaid
flowchart TD
    A(["Input<br/>Webcam · uploaded image · FER-2013 test set"])
    B["Face detection<br/>OpenCV Haar cascade → face region (x, y, w, h)"]
    C["DeepFace<br/>pretrained emotion model<br/>48×48 grayscale face"]
    D["EfficientNetB0<br/>fine-tuned on FER-2013<br/>224×224 RGB face"]
    E["Weighted ensemble<br/>0.4 × DeepFace + 0.6 × EfficientNetB0<br/>→ most likely emotion"]
    F["Smoothing (live mode only)<br/>7-frame majority vote<br/>below 35% confidence → 'uncertain'"]
    G(["Output<br/>emotion label · confidence bars · bounding box<br/>OpenCV window or Streamlit app"])

    A --> B
    B --> C
    B --> D
    C -- "7 class probabilities" --> E
    D -- "7 class probabilities" --> E
    E --> F
    F --> G
```

## How it works

**EfficientNetB0 training** (`train_efficientnet.py`) runs in two phases:
1. **Frozen backbone:** 15 epochs training only the new layers on top.
2. **Fine-tuning:** 30 epochs with the last 30 layers unfrozen, adding mixup (α = 0.2) and label smoothing (0.1).

Class weights are capped at 5.0 to counter the class imbalance.

**Ensemble and live inference** (`ensemble_predictor.py`, `realtime_emotion.py`):
- An OpenCV Haar cascade finds the face.
- Both models predict, and their softmax outputs are averaged with weights 0.4 (DeepFace) and 0.6 (EfficientNetB0).
- In live mode, a 7-frame majority vote smooths the output. Predictions below 35% confidence are shown as "uncertain".
- Prediction runs in a background thread on every 5th frame, so the video stays smooth on a CPU.

**Streamlit app** (`app/streamlit_app.py`) has three tabs: real-time webcam (WebRTC), image upload and snapshot.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

python realtime_emotion.py                 # webcam window, press Q to quit
streamlit run app/streamlit_app.py         # web app
```

The fine-tuned model (`models/efficientnet_fer2013.keras`) and the Haar cascade are included. DeepFace downloads its own weights the first time it runs.

**Training and evaluation.** Download [FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) into `Dataset/train` and `Dataset/test`, with one folder per emotion. Then run:

```bash
python prepare_dataset.py                  # checks the dataset folder
python train_efficientnet.py               # fine-tunes EfficientNetB0 (several hours on CPU)
python ensemble_predictor.py --evaluate    # ensemble evaluation, writes to results/
```

## Project structure

| Path | What it contains |
|---|---|
| `train_efficientnet.py` | EfficientNetB0 fine-tuning |
| `ensemble_predictor.py` | DeepFace + EfficientNetB0 ensemble, with an evaluation mode |
| `realtime_emotion.py` | OpenCV webcam detection with smoothing |
| `app/streamlit_app.py` | Streamlit web app |
| `Emotion_Detection_FER2013.ipynb` | Evaluation notebook: dataset, DeepFace demo, confusion matrix, per-class results |
| `results/` | Classification reports, ensemble confusion matrix, training curves, class distribution |

## Tech stack

Python, TensorFlow/Keras, DeepFace, OpenCV, scikit-learn, Streamlit, streamlit-webrtc
