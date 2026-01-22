# Quick Start Guide

## Setup

1. **Create virtual environment**:
   ```bash
   cd surface-defect-detection
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download dataset**:
   - Visit the NEU Surface Defect Database website
   - Download and extract to `data/raw/`
   - Organize as: `data/raw/train/`, `data/raw/val/`, `data/raw/test/`

## Training

Train a model using the default configuration:

```bash
python scripts/train.py --config configs/train_config.yaml
```

Monitor training progress in the terminal. The best model will be saved to `models/best_model.pth`.

## Evaluation

Evaluate the trained model:

```bash
python scripts/evaluate.py --model-path models/best_model.pth
```

This will output:
- Overall accuracy, precision, recall, F1-score
- Per-class metrics
- Confusion matrix (saved as PNG)
- Detailed classification report

## Inference

Run inference on a single image:

```bash
python scripts/infer.py --image path/to/image.jpg --model models/best_model.pth
```

With test-time augmentation (for better accuracy):

```bash
python scripts/infer.py --image path/to/image.jpg --model models/best_model.pth --tta
```

## API Deployment

### Local Development

Start the FastAPI server:

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Access the interactive API docs at: http://localhost:8000/docs

### Docker Deployment

Build and run with Docker:

```bash
# Build image
docker build -t surface-defect-detection .

# Run container
docker run -p 8000:8000 -v $(pwd)/models:/app/models surface-defect-detection
```

Or use docker-compose:

```bash
docker-compose up -d
```

### Using the API

**cURL example**:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@defect_image.jpg"
```

**Python example**:
```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("defect_image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

## Jupyter Notebooks

Explore the data and experiment with models using the notebooks:

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

Available notebooks:
- `01_data_exploration.ipynb` - Dataset analysis and visualization
- `02_baseline_model.ipynb` - Train and evaluate baseline models
- `03_error_analysis.ipynb` - Analyze model errors and failure cases

## Tips

### Improve Model Performance

1. **Use transfer learning**: Set `model.name: resnet50` in config
2. **Enable data augmentation**: Set `augmentation.enabled: true`
3. **Handle class imbalance**: Set `training.use_class_weights: true`
4. **Use focal loss**: Set `training.loss: focal`
5. **Increase training time**: Adjust `training.num_epochs`

### Deployment Checklist

- [ ] Train model with best hyperparameters
- [ ] Evaluate on test set
- [ ] Analyze failure cases
- [ ] Test API locally
- [ ] Build Docker image
- [ ] Set up monitoring
- [ ] Configure cloud deployment (AWS/GCP/Azure)

## Troubleshooting

**CUDA out of memory**:
- Reduce `batch_size` in config
- Use smaller model (e.g., `mobilenet`)
- Enable gradient checkpointing

**Poor performance**:
- Check class distribution (may be imbalanced)
- Increase training epochs
- Try different learning rates
- Use focal loss for imbalanced data

**API not responding**:
- Check if model file exists at `models/best_model.pth`
- Verify port 8000 is not in use
- Check Docker logs: `docker logs surface-defect-detection-api`

## Next Steps

1. Experiment with different architectures in `configs/train_config.yaml`
2. Add custom augmentations in `src/data/transforms.py`
3. Implement additional evaluation metrics
4. Set up MLflow or Weights & Biases for experiment tracking
5. Deploy to cloud (AWS SageMaker, GCP AI Platform, Azure ML)
