# Dataset Description

This project uses the **NEU Surface Defect Database**, a publicly available dataset
of industrial surface images used for defect classification research.

## Dataset Overview

- **Total images:** 1,800
- **Image size:** 200×200 pixels (grayscale)
- **Number of classes:** 6
- **Distribution:** 300 images per class (balanced)

### Defect Classes

1. **Crazing** - Fine cracks on the surface
2. **Inclusion** - Non-metallic materials in the steel
3. **Patches** - Irregular surface patches
4. **Pitted Surface** - Small depressions or cavities
5. **Rolled-in Scale** - Scale pressed into the surface during rolling
6. **Scratches** - Linear surface damage

## Motivation

The dataset reflects **real-world manufacturing defects** and is suitable for
evaluating computer vision models under controlled but realistic conditions. These
defects are commonly encountered in steel manufacturing and pose significant
quality control challenges.

## Usage

The dataset is used for:
- **Exploratory data analysis** - Understanding defect patterns and characteristics
- **Training and evaluating** defect classification models
- **Benchmarking** multiple architectures (CNN, ResNet, EfficientNet)
- **Testing** robustness to various augmentations and preprocessing

---

## Directory Structure

```
data/
├── raw/                    # Original, unmodified dataset
│   ├── train/              # Training images
│   ├── val/                # Validation images
│   ├── test/               # Test images
│   └── labels.csv          # Defect labels and annotations
│
└── processed/              # Preprocessed and augmented data
    ├── train/              # Processed training data
    ├── val/                # Processed validation data
    └── test/               # Processed test data
```

## Dataset Source

**NEU Surface Defect Database**
- **Link:** http://faculty.neu.edu.cn/yunhyan/NEU_surface_defect_database.html
- **Citation:** If using this dataset, please cite the original paper
- **License:** Check the official website for usage terms

---

## Download Instructions

### Option 1: Automated Download

```bash
python src/data/download.py --dataset neu
```

### Option 2: Manual Download

1. Visit the [NEU Surface Defect Database](http://faculty.neu.edu.cn/yunhyan/NEU_surface_defect_database.html)
2. Download the dataset
3. Extract to `data/raw/`
4. Organize images into train/val/test splits

### Option 3: Alternative Datasets

If you want to experiment with other industrial defect datasets:

**DAGM 2007**
- Synthetic defects on textured backgrounds
- 10 classes
- Link: https://conferences.mpi-inf.mpg.de/dagm/2007/prizes.html

**KolektorSDD**
- Surface defects in electrical commutators
- 399 images with pixel-level annotations
- Link: https://www.vicos.si/resources/kolektorsdd/

**Severstal Steel Defect Detection**
- Kaggle competition dataset
- 4 defect classes with segmentation masks
- Link: https://www.kaggle.com/c/severstal-steel-defect-detection

---

2. **DAGM 2007**
   - Synthetic defects on textured backgrounds
   - 10 classes
   - Link: https://conferences.mpi-inf.mpg.de/dagm/2007/prizes.html

3. **KolektorSDD**
   - Surface defects in electrical commutators
   - 399 images with pixel-level annotations
   - Link: https://www.vicos.si/resources/kolektorsdd/

4. **Severstal Steel Defect Detection**
   - Kaggle competition dataset
   - 4 defect classes with segmentation masks
   - Link: https://www.kaggle.com/c/severstal-steel-defect-detection

## Download Instructions

To download the dataset, run:

```bash
python src/data/download.py --dataset neu
```

Or manually download from the links above and place in `data/raw/`.

## Data Format

- **Images**: JPG or PNG format
- **Labels**: CSV file with columns:
  - `image_id`: Unique identifier
  - `defect_class`: Defect type
  - `bbox`: Bounding box coordinates (if available)

## Data Statistics

After downloading, run the data exploration notebook to see:
- Class distribution
- Image size distribution
- Defect size statistics
- Data quality issues

## Notes

- The `data/raw/` and `data/processed/` directories are gitignored to avoid committing large files
- Ensure sufficient disk space (estimated: 500MB - 2GB depending on dataset)
- For production use, consider using cloud storage (S3, GCS, Azure Blob)
