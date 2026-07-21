# Facial Emotion Detection using Neural Networks

A CNN-based facial emotion recognition system trained on the FER2013 dataset, classifying faces into 7 emotions: **Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral**. Includes a real-time webcam demo using OpenCV face detection.

## Important Note
This project needs the **FER2013 dataset** (`fer2013.csv`, ~35,000 labeled 48x48 grayscale face images) to train, and **TensorFlow**, which aren't available in this environment. The full, correct pipeline is provided below — training must be run on your own machine (or Google Colab, which has a free GPU and TensorFlow pre-installed).

## Features
- Custom CNN (3 conv blocks with batch norm + dropout) for 7-class emotion classification
- Data augmentation (rotation, shift, zoom, flip) during training
- Early stopping + learning-rate reduction on plateau
- Evaluation with classification report and confusion matrix
- **Real-time webcam demo**: detects faces with OpenCV Haar Cascade and overlays the predicted emotion + confidence live

## Tech Stack
- TensorFlow / Keras (CNN model + training)
- OpenCV (face detection, webcam capture)
- scikit-learn (train/val/test split, evaluation metrics)

## Project Structure
```
facial-emotion-detection/
├── src/
│   ├── preprocess.py          # Loads fer2013.csv, builds train/val/test splits
│   ├── model.py                # CNN architecture
│   ├── train.py                # Training loop with augmentation + callbacks
│   ├── evaluate.py             # Test set evaluation + confusion matrix
│   └── realtime_detection.py   # Live webcam emotion detection
├── data/                       # Place fer2013.csv here
├── models/                     # Trained model checkpoints saved here
├── outputs/                    # Training curves, confusion matrix images
└── requirements.txt
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get the dataset
Download `fer2013.csv` from Kaggle: [kaggle.com/datasets/msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013) (or search "FER2013 csv" on Kaggle — a Kaggle account is required, it's free). Place the file at:
```
data/fer2013.csv
```

### 3. Preprocess the data
```bash
cd src
python preprocess.py
```
This creates `data/fer2013_splits.npz` with normalized train/val/test arrays.

### 4. Train the model
```bash
python train.py
```
Trains for up to 60 epochs (early stopping usually kicks in sooner). Typical FER2013 CNNs of this size reach **~65-70% test accuracy** — this is a genuinely hard dataset (low resolution, ambiguous labels, class imbalance), so that range is expected and considered good in published work on it.

The best model is saved to `models/emotion_cnn_best.h5`.

### 5. Evaluate
```bash
python evaluate.py
```
Prints a classification report and saves a confusion matrix to `outputs/`.

### 6. Run the real-time webcam demo
```bash
python realtime_detection.py
```
Opens your webcam, draws a box around each detected face with the predicted emotion and confidence. Press `q` to quit.

## Recommended: Train on Google Colab
If your machine doesn't have a GPU, training will be slow. Free option:
1. Upload `src/`, `data/fer2013.csv`, and `requirements.txt` to Colab.
2. Set Runtime → Change runtime type → GPU.
3. Run `preprocess.py` and `train.py` there.
4. Download the resulting `.h5` model file back to `models/` locally to run `realtime_detection.py` (webcam access needs a local run, not Colab).

## Uploading This Project to GitHub
1. Create a new repository on [github.com/new](https://github.com/new) — name it e.g. `facial-emotion-detection`, and leave "Add a README file" **unchecked**.
2. Extract this project's zip file on your computer.
3. **Before uploading**: don't include `data/fer2013.csv` (it's large — GitHub will reject files over 100MB, and it's already excluded via `.gitignore`) or the trained `.h5` model files if they're large.
4. Open a terminal in the extracted folder and run:
   ```bash
   git init
   git add .
   git commit -m "Initial commit: facial emotion detection CNN"
   git branch -M main
   git remote add origin https://github.com/<your-username>/facial-emotion-detection.git
   git push -u origin main
   ```
5. Refresh your GitHub repo page to see all the files.

## License
MIT
