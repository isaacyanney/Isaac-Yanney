
# Surface Defect Detection (End-to-End Computer Vision Case Study)

> **Note:** Model checkpoints are not committed due to GitHub file size limits.
> To reproduce results, run training to generate `runs/neu_defect_baseline/best.pt`.

## Overview

This project implements an **end-to-end computer vision system** for industrial surface defect detection. The goal is to automatically classify surface defects in steel images using deep learning, and to deploy the trained model as a **production-ready inference API**.

The repository covers the full lifecycle of a real-world ML system:

* data ingestion and preprocessing
* model training and evaluation
* robust metric reporting
* checkpointing and reproducibility
* inference abstraction
* deployment via FastAPI (with Docker support)

This project is intended to demonstrate **practical ML engineering skills**, not just model accuracy.

---

## Problem Statement

In industrial manufacturing, surface defects (e.g. scratches, inclusions, cracks) can significantly reduce product quality and lead to costly downstream failures.

Manual inspection is:

* time-consuming
* subjective
* difficult to scale

The objective is to **automatically classify surface defect types from grayscale images**, enabling faster and more consistent quality control.

---

## Dataset

We use the **NEU Surface Defect Dataset**, a widely used benchmark for industrial defect classification.

**Key characteristics:**

* 6 defect classes
* ~300 images per class
* Grayscale images
* Visually similar classes with subtle texture differences

**Challenges:**

* Class confusion due to similar surface patterns
* Small dataset size (risk of overfitting)
* Realistic noise and texture variability

The dataset is split into training and validation sets using **stratified sampling** to preserve class balance.

---

## Modeling Approach

### Baseline Strategy

Two baselines were considered:

1. **Custom CNN** – sanity check for data pipeline correctness
2. **Transfer Learning (ResNet18)** – strong, efficient baseline for production use

The final system uses **ResNet18 pretrained on ImageNet**, with:

* grayscale images converted to 3 channels
* final classification head replaced for 6 classes

This choice balances:

* performance
* training speed
* interpretability

---

## Training Setup

* **Loss:** CrossEntropyLoss
* **Optimizer:** AdamW
* **Learning Rate Scheduling:** ReduceLROnPlateau
* **Early Stopping:** Validation macro-F1
* **Reproducibility:** Fixed random seeds, saved config per run

All experiments are fully reproducible via saved configuration files.

---

## Evaluation Metrics

Accuracy alone can hide failure modes in multi-class defect detection. We therefore report:

* **Accuracy**
* **Macro F1-score** (primary selection metric)
* **Balanced Accuracy**
* **Per-class Precision / Recall / F1**
* **Confusion Matrix**

> The best model is selected based on **validation macro-F1** to avoid dominance by easy classes.

---

## Results

The ResNet18 baseline achieves **high validation accuracy and macro-F1**, demonstrating strong performance even on visually similar defect types.

A normalized confusion matrix is generated to analyze class-level errors and confusion patterns.

(Confusion matrix image saved under `runs/neu_defect_baseline/confusion_matrix.png`.)

---

## Deployment (FastAPI)

The trained model is deployed as a **FastAPI inference service**.

### Features

* `/health` endpoint for service monitoring
* `/predict` endpoint for image classification
* Returns:

   * predicted class
   * confidence score
   * top-k predictions
   * request ID
   * inference latency (ms)

### Start the API

```bash
python -m uvicorn src.api.app:app --app-dir . --host 0.0.0.0 --port 8001
```

### Health Check

```bash
curl http://127.0.0.1:8001/health
```

### Prediction Example

```bash
curl -X POST "http://127.0.0.1:8001/predict?top_k=3" \
   -F "file=@demo_images/patches_289.jpg"
```

---

## Docker Support

The project includes a Dockerfile for containerized deployment.

```bash
docker build -t surface-defect-api .
docker run -p 8001:8000 surface-defect-api
```

---

## Limitations & Future Work

* Dataset size limits generalization
* Confidence calibration could be improved
* No temporal or sequence modeling

**Future extensions:**

* temperature scaling for calibrated probabilities
* active learning for data-efficient labeling
* defect localization (segmentation)
* model monitoring and drift detection

---

## Key Takeaways

This project demonstrates:

* end-to-end ML system design
* production-oriented evaluation
* clean code organization
* reproducible experimentation
* deployable inference services

It reflects how computer vision systems are built and shipped in real industrial environments.

- **Validation Accuracy:** 1.00
- **Validation Macro-F1:** 1.00

### Confusion Matrix Visualization

The normalized confusion matrix for the validation set:

![Confusion Matrix](runs/neu_defect_baseline/confusion_matrix.png)

### Full Evaluation Output

The complete evaluation metrics and per-class results can be found in:

`runs/neu_defect_baseline/eval.txt`

---
## Results (Baseline: ResNet18)
Best checkpoint selected by **validation macro-F1**.

- Validation Accuracy: ~1.00
- Validation Macro-F1: ~1.00

Confusion matrix (normalized):

![Confusion Matrix](runs/neu_defect_baseline/confusion_matrix.png)

Full evaluation output: `runs/neu_defect_baseline/eval.txt`
# Automated Surface Defect Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## Overview

Manual inspection of industrial surfaces (steel, fabric, manufactured parts) is slow, costly, and error-prone.

This project builds an **end-to-end computer vision system** for automated surface defect detection using deep learning, emphasizing:
- ✅ **Production-ready code structure**
- ✅ **Robust baseline methodology** (Simple CNN → ResNet18)
- ✅ **Senior-level metrics** (Macro F1, balanced accuracy, per-class analysis)
- ✅ **Clean training/evaluation pipeline**
- ✅ **Deployment-ready API**

---

## Quick Start

```bash
# Train Baseline A (Simple CNN)
python run.py train --config configs/baseline_config.yaml

# Train Baseline B (ResNet18)
# Edit config: model.name = 'resnet18'
python run.py train --config configs/baseline_config.yaml

# Evaluate on test set
python run.py eval \
    --config configs/baseline_config.yaml \
    --checkpoint models/resnet18_best.pth
```

📖 **[Complete setup guide →](docs/CONSOLIDATED_STRUCTURE.md)**  
⚡ **[Cheat sheet →](docs/CHEATSHEET.md)**

---

## Problem Statement

In manufacturing environments, surface defects lead to:
- Increased production costs
- Safety risks  
- Reduced product quality

**Project Goals:**
- Detect surface defects from images
- Classify defect types (6 classes)
- Provide production-ready deployment system

---

## Dataset

### NEU Surface Defect Database

This project uses the **NEU Surface Defect Database**, a widely-used benchmark dataset for industrial defect detection research.

**Dataset Specifications:**
- **Total Images:** 1,800 grayscale images (200×200 pixels)
- **Classes:** 6 types of steel surface defects
- **Distribution:** 300 images per class (balanced)
- **Source:** Northeastern University (China)

**Defect Types:**
1. **Crazing** - Fine cracks on the surface
2. **Inclusion** - Non-metallic materials in the steel
3. **Patches** - Irregular surface patches
4. **Pitted Surface** - Small depressions or cavities
5. **Rolled-in Scale** - Scale pressed into surface during rolling
6. **Scratches** - Linear surface damage

**Why This Dataset?**
- Reflects real-world manufacturing defects
- Balanced classes allow fair model comparison
- Standard benchmark in academic research
- Moderate size suitable for iterative experimentation

**Key Challenges:**
- Grayscale images require robust feature extraction
- Subtle differences between some defect types
- Need for generalization to varying surface conditions
- Real-time inference requirements for production

📄 **[View detailed dataset documentation →](data/README.md)**

**Dataset Handling:**
- Data exploration and visualization
- Handling class imbalance with weighted sampling
- Reproducible preprocessing pipelines
- Advanced augmentation strategies

---

## Approach

The project follows a **production-focused ML pipeline** that emphasizes real-world best practices:

### 1. Data Exploration & Validation
- Visual inspection of defect patterns
- Integrity checks for corrupt/mislabeled images
- Class distribution analysis with implications for metrics
- Statistical analysis for normalization strategy
- Data-driven augmentation recommendations

📓 **[View data exploration notebook →](notebooks/01_data_exploration.ipynb)**

### 2. Baseline Models (Start Simple, Establish Strong Reference)

**Baseline Strategy:**
- **Baseline A (Day 1)**: Simple CNN - sanity check pipeline, catch data issues
- **Baseline B (Real)**: ResNet18 - strong performance fast, credible benchmark

**Production-Grade Metrics:**
- **Macro F1** (primary) - treats each defect class equally
- Per-class Precision/Recall/F1 - reveals which defects are hard
- Confusion Matrix - shows class mixing patterns
- Balanced Accuracy - robust to imbalance

> _"We select the best model by validation macro-F1 to avoid performance being dominated by easy classes."_

📓 **[Train baseline models →](notebooks/02_baseline_models.ipynb)**  
📖 **[Baseline strategy guide →](docs/BASELINE_STRATEGY.md)**  
⚡ **[Quick reference →](docs/BASELINE_QUICKREF.md)**

### 3. Model Development & Iteration
- Transfer learning using pretrained backbones (ResNet, EfficientNet)
- Advanced augmentation strategies (domain-specific)
- Class imbalance handling (focal loss, class weights)
- Ensemble methods for improved robustness

### 4. Evaluation & Error Analysis

**Metrics Used:**
- **Accuracy** - Overall correctness (reference only, can hide imbalance)
- **Macro F1** ⭐ - Primary metric: average F1 across all defect classes (fair to imbalanced data)
- **Balanced Accuracy** - Robust to class imbalance, normalizes per-class performance
- **Per-Class Metrics** - Precision, Recall, F1 per defect type (identify hard-to-detect defects)
- **Confusion Matrix** - Shows which defects are confused with each other
- **Selection Rule** - Best model = highest validation Macro F1 (not accuracy or loss)

Additional Analysis:
- Systematic failure case analysis
- Identification of confusion patterns
- Performance by defect type and severity
- Test-time augmentation (TTA) for robustness

### 5. Deployment
- FastAPI REST API with async support
- Dockerized service for reproducibility
- Batch inference capabilities
- Health checks and monitoring endpoints

---

## Tech Stack
- **Python 3.10+**
- **PyTorch** - Deep learning framework
- **OpenCV** - Image processing
- **FastAPI** - REST API framework
- **Docker** - Containerization
- **NumPy, Pandas, Matplotlib** - Data analysis and visualization

---

## Project Structure

```
surface-defect-detection/
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── setup.py                     # Package installation
├── .gitignore                   # Git ignore rules
├── Dockerfile                   # Docker container definition
├── docker-compose.yml           # Multi-container orchestration
│
├── data/                        # Data directory (gitignored)
│   ├── raw/                     # Original dataset
│   ├── processed/               # Preprocessed data
│   └── README.md                # Dataset documentation
│
├── notebooks/                   # Jupyter notebooks for exploration
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_model.ipynb
│   └── 03_error_analysis.ipynb
│
├── configs/                     # Configuration files
│   ├── train_config.yaml        # Training configuration
│   └── model_config.yaml        # Model architecture configuration
│
├── src/                         # Source code
│   ├── __init__.py
│   ├── data/                    # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── dataset.py           # PyTorch Dataset classes
│   │   ├── transforms.py        # Data augmentation
│   │   └── download.py          # Dataset download utilities
│   │
│   ├── models/                  # Model architectures
│   │   ├── __init__.py
│   │   ├── baseline.py          # Baseline CNN
│   │   ├── resnet.py            # Transfer learning models
│   │   └── utils.py             # Model utilities
│   │
│   ├── training/                # Training logic
│   │   ├── __init__.py
│   │   ├── trainer.py           # Training loop
│   │   ├── losses.py            # Custom loss functions
│   │   └── metrics.py           # Evaluation metrics
│   │
│   ├── evaluation/              # Evaluation and analysis
│   │   ├── __init__.py
│   │   ├── evaluate.py          # Model evaluation
│   │   └── visualize.py         # Visualization utilities
│   │
│   └── utils/                   # General utilities
│       ├── __init__.py
│       ├── config.py            # Configuration loading
│       └── logging.py           # Logging setup
│
├── api/                         # FastAPI deployment
│   ├── __init__.py
│   ├── main.py                  # FastAPI application
│   ├── schemas.py               # Request/response models
│   └── inference.py             # Inference logic
│
├── models/                      # Saved model checkpoints (gitignored)
│   └── .gitkeep
│
├── tests/                       # Unit tests
│   ├── __init__.py
│   ├── test_dataset.py
│   ├── test_models.py
│   └── test_api.py
│
└── scripts/                     # Training and evaluation scripts
    ├── train.py                 # Main training script
    ├── evaluate.py              # Model evaluation script
    └── infer.py                 # Inference script
```

---

## Getting Started

### Prerequisites
- Python 3.10 or higher
- CUDA-capable GPU (recommended)
- Docker (for deployment)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/isaacyanney/Isaac-Yanney.git
   cd Isaac-Yanney/surface-defect-detection
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download dataset**
   ```bash
   python src/data/download.py
   ```

---

## Usage

### 1. Data Exploration
Explore the dataset using Jupyter notebooks:
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

### 2. Training
Train a model using the training script:
```bash
python scripts/train.py --config configs/train_config.yaml
```

### 3. Evaluation
Evaluate trained model:
```bash
python scripts/evaluate.py --model-path models/best_model.pth
```

### 4. Inference
Run inference on new images:
```bash
python scripts/infer.py --image path/to/image.jpg --model models/best_model.pth
```

### 5. API Deployment
Start the FastAPI server:
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Access the API documentation at: `http://localhost:8000/docs`

### 6. Docker Deployment
Build and run with Docker:
```bash
docker build -t surface-defect-detection .
docker run -p 8000:8000 surface-defect-detection
```

Or using docker-compose:
```bash
docker-compose up
```

---

## Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Baseline CNN | TBD | TBD | TBD | TBD |
| ResNet50 | TBD | TBD | TBD | TBD |
| EfficientNet | TBD | TBD | TBD | TBD |

*Results will be updated after training*

---

## API Endpoints

### POST /predict
Predict defects in an uploaded image.

**Request:**
```json
{
  "image": "base64_encoded_image_string"
}
```

**Response:**
```json
{
  "prediction": "defect_class",
  "confidence": 0.95,
  "bounding_box": [x, y, width, height],
  "processing_time_ms": 45
}
```

---

## Key Features

- ✅ **End-to-end pipeline** from data to deployment
- ✅ **Production-ready** FastAPI inference service
- ✅ **Comprehensive evaluation** with multiple metrics
- ✅ **Error analysis** to understand failure modes
- ✅ **Docker support** for easy deployment
- ✅ **Modular code** for easy experimentation
- ✅ **Unit tests** for reliability

---

## Future Improvements

- [ ] Real-time video stream processing
- [ ] Active learning for continuous improvement
- [ ] Model quantization for edge deployment
- [ ] Multi-defect detection (object detection approach)
- [ ] Explainability (GradCAM, LIME)
- [ ] Model monitoring and drift detection

---

## Current Status

🚧 **In progress**

- Data exploration and baseline model implementation
- Initial training and evaluation experiments

---

## Next Steps

- Improve model robustness with advanced augmentations
- Compare multiple architectures
- Add model monitoring and experiment tracking
- Optimize inference performance

---

## Motivation

This project is designed to mirror **real-world computer vision work**:
not just training a model, but building a system that can be deployed,
evaluated, and improved over time.

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## Contact

**Isaac Yanney**  
AI & Computer Vision Engineer  
GitHub: [@isaacyanney](https://github.com/isaacyanney)

---

## Acknowledgments

- Dataset: [Include dataset source and citation]
- Inspired by real-world manufacturing challenges
- Built with best practices for production ML systems
