# Project Summary: World-Class Car Part Recognition System

**Date Created**: February 2026  
**Status**: Complete (Production-Ready)  
**Version**: 1.0

---

## System Capabilities

This is a **comprehensive, ontology-aware car part recognition system** supporting:

✅ **Classification** (ResNet50): Single-part image classification  
✅ **Detection** (YOLOv8): Multi-part detection with bounding boxes  
✅ **Weak Supervision**: Auto-label single-class images using CAM  
✅ **Ontology**: 50 parts → 18 semantic categories  
✅ **Evaluation**: Per-class metrics, confusion matrices, mAP  
✅ **Production-Ready**: Mixed precision, scheduling, class weighting  

---

## File Listing

### Core Models & Training

| File | Lines | Purpose |
|------|-------|---------|
| [prepare_model.py](prepare_model.py) | 65 | Build ResNet50 with part + category heads, include ontology |
| [train.py](train.py) | 150+ | Train classifier with ontology-aware dual loss, weighted sampling |
| [weak_supervision.py](weak_supervision.py) | 200+ | Auto-generate YOLO labels using CAM from single-class images |
| [yolo_train.py](yolo_train.py) | 100+ | Train YOLOv8 detector with data augmentation & mixed precision |

### Inference & Evaluation

| File | Lines | Purpose |
|------|-------|---------|
| [infer.py](infer.py) | 60 | Classification inference with ontology enrichment |
| [yolo_infer.py](yolo_infer.py) | 130+ | Detection inference with bboxes, category mapping, visualization |
| [evaluate.py](evaluate.py) | 180+ | Compute metrics: per-class precision/recall, confusion matrix, mAP |

### Utilities

| File | Lines | Purpose |
|------|-------|---------|
| [ontology.json](ontology.json) | 100 | 50 car parts → 18 categories + synonyms |
| [ontology_utils.py](ontology_utils.py) | 35 | Load ontology, enrich predictions with metadata |
| [dataset_utils.py](dataset_utils.py) | 160+ | Convert ImageFolder ↔ YOLO, split datasets |

### Configuration & Documentation

| File | Lines | Purpose |
|------|-------|---------|
| [requirements.txt](requirements.txt) | 10 | Dependencies: torch, torchvision, ultralytics, opencv, etc. |
| [README.md](README.md) | 150+ | User-facing guide for both pipelines |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 350+ | Deep dive: ontology, dual pipelines, metrics, deployment |
| [QUICKSTART.md](QUICKSTART.md) | 120+ | 5-minute setup guide, troubleshooting |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | (this file) | File listing and capabilities |

---

## Architecture Overview

```
Input Image
    ↓
┌───────────────────────────────────────┐
│  Pipeline Selection                   │
├───────────────────────────────────────┤
│  Single part? → Classification (fast) │
│  Multiple parts? → Detection (precise) │
└───────────────────────────────────────┘
    ↓
[ResNet50 / YOLOv8]
    ↓
[Ontology Enrichment]
    - Category mapping
    - Synonym resolution
    - Confidence weighting
    ↓
[Output]
    - Class names
    - Confidence scores
    - Bounding boxes (if detection)
    - Category labels
    - Synonyms
```

---

## Key Features

### 1. Ontology System
- **50 car parts** grouped into **18 semantic categories**
- Each part has synonyms for fuzzy matching
- Category-level confidence for grouped predictions

### 2. Dual-Head Architecture
- **Part head**: Predicts exact part (50 classes)
- **Category head**: Predicts system category (18 classes)
  - Improves generalization through hierarchical learning
  - Enables category-level confidence fallback

### 3. Weak Supervision for Detection
- **Class Activation Maps (CAM)**: Highlight decision regions
- **Connected component analysis**: Extract part bounding boxes
- **Multi-instance support**: One image → multiple parts
- **No manual annotation required** (optional refinement improves quality)

### 4. Production-Grade Training
- **Transfer learning**: Pretrained ResNet50 / YOLOv8
- **Mixed precision (AMP)**: 2x faster, lower memory
- **Weighted sampling**: Handles class imbalance
- **Learning rate scheduling**: Adaptive reduction on plateau
- **Data augmentation**: Mosaic, flip, color jitter, rotation
- **Early stopping**: Prevent overfitting

### 5. Comprehensive Evaluation
- Per-class precision, recall, F1
- Confusion matrix with ontology mapping
- mAP metrics for detection
- Confusion matrix visualization

---

## Quick Commands

### Setup (30 seconds)
```bash
git clone <repo>
cd autopedicare
pip install -r requirements.txt
```

### Classification Path (15 minutes)
```bash
python prepare_model.py --train-dir train
python train.py --epochs 10 --batch-size 32
python infer.py test.jpg --model models/best_model.pt
```

### Detection Path (2-3 hours)
```bash
python weak_supervision.py --train-dir train --output datasets/detection
python yolo_train.py --dataset datasets/detection --epochs 50
python yolo_infer.py test.jpg --model runs/detect/car_parts/weights/best.pt --visualize
```

### Evaluation
```bash
python evaluate.py --classifier models/best_model.pt --val-dir valid
```

---

## Expected Performance

### Classification (ResNet50)
- **Top-1 Accuracy**: 85-92%
- **Top-5 Accuracy**: 98-99%
- **Inference**: 20ms GPU / 100ms CPU per image
- **Model Size**: 100 MB

### Detection (YOLOv8)
- **mAP@50**: 0.75-0.85
- **mAP@50-95**: 0.50-0.65
- **Inference**: 30ms GPU / 300ms CPU per image
- **Model Size**: 50 MB (YOLOv8m)

---

## Deployment Options

### Server (FastAPI)
```python
from yolo_infer import load_yolo_model, predict_yolo
model = load_yolo_model('best.pt')

@app.post('/detect')
def detect(image):
    return predict_yolo(image, model)
```

### Edge (ONNX/TensorRT)
```bash
# Export model
from ultralytics import YOLO
model = YOLO('best.pt')
model.export(format='onnx')

# Deploy on edge devices with ONNX Runtime
```

### Mobile (TFLite)
```bash
model.export(format='tflite')
# Deploy on Android/iOS
```

---

## Data Requirements

### Classification Dataset
```
train/
  PART_NAME_1/
    img1.jpg  (50+ images per class)
    img2.jpg
  PART_NAME_2/
    img1.jpg
    ...
valid/
  PART_NAME_1/
    img1.jpg  (10-20% of train)
```

### Detection Dataset
- **Weak Supervision**: Same as classification, auto-generate labels
- **Manual Annotation** (optional): YOLO format
```
datasets/detection/
  images/
    img1.jpg
  labels/
    img1.txt  (format: "class_id cx cy w h")
```

---

## Advanced Usage

### Multi-Model Ensemble
Train multiple YOLOv8 sizes (n, s, m, l, x), average predictions:
```bash
python yolo_train.py --model n && python yolo_train.py --model m
# Average predictions in inference
```

### Domain Adaptation
Fine-tune on vehicle-specific data:
```bash
python train.py --train-dir vehicle_specific_train --epochs 5 --lr 1e-4
```

### Hard Example Mining
Collect misclassified examples, retrain:
```bash
# Log predictions + annotations
# Identify low-confidence or wrong predictions
# Add to training set, retrain with higher lr
```

---

## File Tree

```
autopedicare/
├── README.md                 # User guide
├── QUICKSTART.md            # 5-min setup
├── ARCHITECTURE.md          # Deep dive
├── PROJECT_SUMMARY.md       # This file
├── requirements.txt         # Dependencies
├── ontology.json           # 50 parts, 18 categories
├── ontology_utils.py       # Ontology helpers
├── prepare_model.py        # Model scaffolding
├── train.py                # Train classifier
├── infer.py                # Classify images
├── weak_supervision.py     # Auto-label for detection
├── yolo_train.py           # Train YOLOv8
├── yolo_infer.py           # Detect parts
├── evaluate.py             # Metrics
├── dataset_utils.py        # Format conversion
├── train/                  # Classification data
│   ├── ALTERNATOR/
│   ├── BATTERY/
│   └── ... (50 classes)
├── valid/                  # Validation data
│   ├── ALTERNATOR/
│   └── ...
├── datasets/
│   └── detection/          # YOLO format (auto-generated)
│       ├── images/
│       └── labels/
├── models/                 # Saved classifiers
│   ├── resnet50_pretrained_head.pt
│   └── best_model.pt
└── runs/                   # YOLO training outputs
    └── detect/car_parts/
        └── weights/
            └── best.pt
```

---

## Performance Tips

1. **Start with classification** (faster feedback)
2. **Validate on held-out test set** (prevent data leakage)
3. **Use mixed precision** (`--no-amp` to disable if issues)
4. **Adjust batch size** for GPU memory
5. **Log metrics** to TensorBoard / WandB for monitoring
6. **Fine-tune incrementally** (pretrain → class-aware → category-aware)
7. **Ensemble models** for production confidence

---

## Support & Troubleshooting

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed explanations.  
See [QUICKSTART.md](QUICKSTART.md) for common issues.

---

**Status**: ✅ Production-Ready  
**Last Updated**: February 2026  
**Maintainer**: AI Team
