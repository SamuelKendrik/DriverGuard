# DriverGuard 🚗
### Real-Time Driver Drowsiness Monitoring System Using Deep Learning

DriverGuard is an experimental computer vision project that monitors potential driver drowsiness using a webcam. It uses two separate Convolutional Neural Networks (CNNs) to detect eye state and yawning, then combines these signals with a drowsiness monitoring engine.

The application provides a live webcam feed and a Streamlit dashboard displaying detection results, confidence scores, PERCLOS estimation, and driver alert status.

> **Disclaimer:** DriverGuard is an educational prototype. It is not a certified driving-safety system and must not be relied upon as the sole method of preventing accidents.

---

## Features

- **Eye State Detection:** Classifies eye images as OPEN or CLOSED.
- **Yawn Detection:** Classifies face images as YAWNING or NO YAWN.
- **Real-Time Webcam Monitoring:** Processes webcam frames using OpenCV.
- **Drowsiness Monitoring:** Tracks prolonged eye closure and yawning.
- **PERCLOS Estimation:** Estimates the proportion of monitored samples classified as eye-closed.
- **Live Dashboard:** Displays monitoring results using Streamlit.
- **Alert Status:** Shows NORMAL, WARNING, or DROWSY based on experimental thresholds.

## System Architecture

DriverGuard uses two independent binary CNN models.

| Model | Input | Output |
|---|---|---|
| Eye CNN | Eye image | OPEN / CLOSED |
| Yawn CNN | Face image | NO YAWN / YAWNING |

The webcam pipeline uses OpenCV Haar Cascade classifiers to locate faces and eyes. The detected regions are passed to the corresponding CNN models.

The predictions are then processed by the Drowsiness Engine, which tracks eye closure duration, yawn events, and PERCLOS.

```text
Webcam Input
     |
     v
OpenCV Face and Eye Detection
     |
     +----------------------+
     |                      |
     v                      v
Eye Region              Face Region
     |                      |
     v                      v
Eye CNN                 Yawn CNN
     |                      |
     v                      v
OPEN / CLOSED           YAWNING / NO YAWN
     |                      |
     +----------+-----------+
                |
                v
       Drowsiness Engine
                |
                v
    PERCLOS and Alert Status
                |
                v
       Streamlit Dashboard
```

## Technologies Used

- Python 3.11
- TensorFlow 2.16.1
- Keras 3.3.3
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- Streamlit-WebRTC

## Dataset

The project uses the [Drowsiness Dataset from Kaggle](https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset), which contains four image categories:

| Category | Description | Images |
|---|---|---:|
| Closed | Closed-eye images | 726 |
| Open | Open-eye images | 726 |
| no_yawn | Non-yawning images | 725 |
| yawn | Yawning images | 723 |
| **Total** | | **2,900** |

**Original dataset:** [Drowsiness Dataset – Kaggle](https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset)

The dataset is divided into two binary classification tasks:

- **Eye detection:** Closed vs. Open
- **Yawn detection:** no_yawn vs. yawn

The dataset was split into training, validation, and testing subsets. The test set was kept separate from threshold selection.

The dataset files are not included in this repository. Download the dataset from Kaggle and place the extracted image folders inside the project's `train/` directory.

**Note:** The original dataset images are not included in this repository. Dataset access and redistribution depend on the original dataset's license and source.

## Model Training

Both models use a CNN architecture with:

- Convolutional layers with 32, 64, and 128 filters.
- Max pooling.
- Global average pooling.
- A dense layer with 128 units.
- Dropout for regularization.
- Sigmoid output for binary classification.
- Binary cross-entropy loss.
- Adam optimizer.

Data augmentation is applied during training using random horizontal flipping, rotation, and zoom.

Training uses EarlyStopping and ReduceLROnPlateau callbacks.

## Model Evaluation

The following results were obtained from the held-out test datasets.

### Eye State CNN

**Test accuracy: 94.50%**

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Closed | 97.09% | 91.74% | 94.34% |
| Open | 92.17% | 97.25% | 94.64% |
| **Macro average** | **94.91%** | **94.50%** | **94.49%** |

Test samples: 218

Confusion matrix:

| Actual / Predicted | Closed | Open |
|---|---:|---:|
| Closed | 100 | 9 |
| Open | 3 | 106 |

### Yawn Detection CNN

**Test accuracy: 69.59%**

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| no_yawn | 71.29% | 66.06% | 68.57% |
| yawn | 68.10% | 73.15% | 70.54% |
| **Macro average** | **69.70%** | **69.61%** | **69.55%** |

Test samples: 217

Confusion matrix:

| Actual / Predicted | no_yawn | yawn |
|---|---:|---:|
| no_yawn | 72 | 37 |
| yawn | 29 | 79 |

### Threshold Selection

The classification thresholds were selected using validation data:

| Model | Selected Threshold |
|---|---:|
| Eye CNN | 0.65 |
| Yawn CNN | 0.40 |

These thresholds were then used for the final test evaluation.

### Evaluation Discussion

The eye-state model achieved a stronger classification result than the yawn model. The yawn model still produces a meaningful baseline, but its classification errors show that further improvement is needed.

The results are image-level evaluation results. They do not establish reliable performance across different drivers, lighting conditions, camera positions, or real-world driving environments.

## Drowsiness Monitoring Logic

The Drowsiness Engine combines model predictions with temporal indicators.

| Indicator | Experimental Threshold |
|---|---:|
| Eye closure warning | 1.5 seconds |
| Eye closure drowsy alert | 3.0 seconds |
| Yawn warning | 1.0 second |
| Warning PERCLOS | 20% |
| Drowsy PERCLOS | 40% |
| PERCLOS window | 60 seconds |

The dashboard displays three states:

- **NORMAL:** No current alert condition.
- **WARNING:** One or more experimental warning conditions have been reached.
- **DROWSY:** One or more stronger alert conditions have been reached.

These are project-defined experimental thresholds, not medically validated or industry-certified values.

## Project Structure

```text
DriverGuard/
│
├── app/
│   └── streamlit_app.py
│
├── dataset/
│   ├── binary/
│   └── processed/
│
├── models/
│   ├── driverguard_eye.weights.h5
│   └── driverguard_yawn.weights.h5
│
├── outputs/
│   ├── plots/
│   │   ├── eye_accuracy.png
│   │   ├── eye_loss.png
│   │   ├── yawn_accuracy.png
│   │   ├── yawn_loss.png
│   │   ├── eye_test_confusion_matrix.png
│   │   └── yawn_test_confusion_matrix.png
│   │
│   └── reports/
│       ├── eye_history.csv
│       ├── yawn_history.csv
│       ├── eye_test_predictions.csv
│       └── yawn_test_predictions.csv
│
├── scripts/
│   ├── prepare_dataset.py
│   ├── prepare_binary_datasets.py
│   ├── train_binary.py
│   ├── evaluate_binary.py
│   ├── tune_threshold.py
│   ├── evaluate_tuned.py
│   ├── webcam_test.py
│   └── test_drowsiness_engine.py
│
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── model_binary.py
│   └── drowsiness_engine.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd DriverGuard
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Prepare the dataset

Place the original dataset into the expected folder structure:

```text
train/
├── Closed/
├── Open/
├── no_yawn/
└── yawn/
```

Then run:

```bash
python scripts/prepare_dataset.py
python scripts/prepare_binary_datasets.py
```

### 5. Train the models

```bash
python scripts/train_binary.py
```

The trained model weights will be saved in the `models/` directory.

### 6. Evaluate the models

```bash
python scripts/evaluate_binary.py
python scripts/tune_threshold.py
python scripts/evaluate_tuned.py
```

### 7. Launch the application

```bash
python -m streamlit run app/streamlit_app.py
```

Allow browser camera access when prompted.

**Important:** The Streamlit application expects the trained model weights to exist in the `models/` directory.

## Future Improvements

- Improve yawn detection accuracy.
- Increase dataset diversity and size.
- Evaluate generalization across different subjects.
- Improve face and eye detection under different lighting conditions.
- Explore more robust face and eye localization methods.
- Add a more detailed monitoring history.
- Evaluate real-time processing performance.
- Test with more participants and different webcam configurations.

## Project Limitations

- The models were trained on a relatively small image dataset.
- The current evaluation uses image-level splits, not confirmed subject-independent splits.
- Haar Cascade detection can be affected by lighting, face angle, and occlusion.
- Webcam predictions may differ from offline test performance.
- PERCLOS is estimated from sampled model predictions and is not a validated physiological measurement.
- The system has not been validated for actual driving use.

## Author

**Samuel Kendrik Mursali**

Computer Science Student

GitHub: [SamuelKendrik](https://github.com/SamuelKendrik)

---

*DriverGuard — Deep Learning, Computer Vision, and Real-Time Monitoring.*
