# Car Part Recognition System - Architecture & Implementation Guide

## Overview

This system is a **production-ready, world-class car part recognition pipeline** combining:
1. **Classification (ResNet50)**: Fast, single-class predictions with ontology enrichment
2. **Detection (YOLOv8)**: Multi-part localization in real-world scenarios
3. **Ontology**: Semantic understanding of 50 car parts across 18 categories

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│               Raw Dataset (train/, valid/)                  │
│         Single-class images: AIR COMPRESSOR/img.jpg          │
└─────────────────┬───────────────────────────────────────────┘
                  │
         ┌────────┴─────────┐
         │                  │
    ┌────▼────┐      ┌──────▼──────┐
    │ Pipeline 1     │  Pipeline 2  │
    │Classification │  Detection   │
    └────┬────┘      └──────┬───────┘
         │                  │
    ResNet50          YOLOv8 + CAM
     (top-1)         (multiple boxes)
         │                  │
    ┌────▼──────────────────▼────┐
    │   Ontology Enrichment       │
    │ - Category mapping          │
    │ - Synonyms resolution       │
    │ - Semantic grouping         │
    └────┬───────────────────────┘
         │
    ┌────▼─────────────────────┐
    │  Output                  │
    │ - Class + Confidence     │
    │ - BBox (if detection)    │
    │ - Category + Synonyms    │
    └──────────────────────────┘
```

---

## Key Components

### 1. Ontology System (`ontology.json`, `ontology_utils.py`)

**50 car parts** organized into **18 categories**:
- **Engine**: Camshaft, Crankshaft, Cylinder Head, Engine Block, Engine Valve, Oil Pan, Piston, Valve Lifter
- **Electrical**: Alternator, Battery, Fuse Box, Ignition Coil, Instrument Cluster, Starter
- **Brakes**: Brake Caliper, Brake Pad, Brake Rotor, Vacuum Brake Booster
- **Suspension**: Coil Spring, Leaf Spring, Lower Control Arm
- **Cooling**: Overflow Tank, Radiator, Radiator Fan, Radiator Hose, Thermostat, Water Pump
- **Fuel**: Carburetor, Fuel Injector, Gas Cap
- **Transmission**: Clutch Plate, Pressure Plate, Torque Converter, Transmission
- **Exhaust**: Muffler
- **Filters**: Oil Filter
- **Sensors**: Oil Pressure Sensor, Oxygen Sensor
- **Ignition**: Distributor, Spark Plug
- **Lighting**: Headlights, Taillights
- **Body**: Side Mirror, Spoiler
- **Wheels**: Rim
- **Accessories**: Radio, Shift Knob, Window Regulator
- **Air & HVAC**: Air Compressor
- **Steering**: Idler Arm
- **Interior**: Shift Knob

Each part maps to synonyms (e.g., "OXYGEN SENSOR" → ["oxygen sensor", "O2 sensor"]).

**Benefits**:
- Structured reasoning about part relationships
- Cross-part similarity queries ("what other electrical parts?")
- Improved generalization through category-level training

### 2. Classification Pipeline (ResNet50)

**Purpose**: Fast, high-accuracy classification when image contains a single part.

**Architecture**:
```
ResNet50 (pretrained on ImageNet)
  ├─ Frozen backbone (layer1-4)
  ├─ Part head: FC(2048 → 50 classes)
  └─ Category head: FC(2048 → 18 categories)  [optional]
```

**Features**:
- Transfer learning from ImageNet
- Dual-head loss: part classification + category classification (weighted)
- Weighted sampler: addresses class imbalance
- Mixed precision (AMP): 2x faster training
- Learning rate scheduling: adaptive reduction on plateau
- Ontology-aware training: category head improves generalization

**Training Script**: `train.py`
```bash
python train.py --train-dir train --val-dir valid --epochs 10 --batch-size 32 --out models/best_model.pt
```

**Inference**: `infer.py`
```bash
python infer.py path/to/image.jpg --model models/best_model.pt --topk 5
```
Returns: `class_name (category) : confidence`

---

### 3. Detection Pipeline (YOLOv8)

**Purpose**: Detect multiple car parts per image with bounding boxes and confidence scores.

**Architecture**: YOLOv8 (nano/small/medium/large/xlarge)
- Anchor-free detection
- CSPDarknet backbone
- Multi-scale detection heads
- Efficient NMS

**Key Strength**: Multi-label support—images can contain multiple parts.

#### Step 1: Weak Supervision (`weak_supervision.py`)

**Problem**: Manual bounding-box annotation is expensive.

**Solution**: Automatically generate pseudo-labels using:
1. **Class Activation Maps (CAM)**: Highlight regions important for classification
2. **Connected component analysis**: Extract individual part regions
3. **Fallback**: Full image bounding box if CAM is weak

```bash
python weak_supervision.py --train-dir train --output datasets/detection
```

**Input**: `train/CLASS_NAME/*.jpg` (single-class images)

**Output**: YOLO format
```
datasets/detection/
  images/
    part1.jpg
    part2.jpg
  labels/
    part1.txt  (format: "class_id cx cy w h" normalized)
    part2.txt
  dataset.yaml
```

**Algorithm**:
```python
for each image in class folder:
  1. Compute CAM from pretrained classifier
  2. Threshold CAM at 0.3
  3. Find connected components
  4. Extract bounding box from each component
  5. Convert to YOLO format (cx, cy, w, h) normalized
  6. Save to labels/ folder
```

**Limitations**: Assumes single-class images. For multi-class images, you can:
- Manually annotate (Roboflow, Label Studio)
- Use stronger models (Faster R-CNN for region proposals)
- Combine multiple single-class predictions

#### Step 2: Training (`yolo_train.py`)

```bash
python yolo_train.py --dataset datasets/detection --epochs 50 --batch-size 16 --model m
```

**Hyperparameters**:
- `--model`: n=nano (fastest), m=medium (balanced), x=xlarge (best accuracy)
- `--epochs`: 50-100 typically sufficient
- `--batch-size`: adjust based on GPU memory (16 for RTX 2080, 32+ for A100)

**Training Features**:
- Data augmentation: mosaic, flip, color jitter, rotation
- Mixed precision (FP16): 2x speedup
- Early stopping: patience=5
- ReduceLROnPlateau: adaptive LR reduction

**Output**: `runs/detect/car_parts/weights/best.pt`

#### Step 3: Inference (`yolo_infer.py`)

```bash
python yolo_infer.py image.jpg --model runs/detect/car_parts/weights/best.pt --topk 10 --visualize
```

**Output** (per detection):
```
{
  "class_name": "BRAKE PAD",
  "confidence": 0.95,
  "category": "Brakes",
  "bbox": [x1, y1, x2, y2],           # pixel coordinates
  "bbox_norm": [cx, cy, w, h],        # normalized YOLO format
  "synonyms": ["pad"]
}
```

**Visualization**: Draws bounding boxes + labels + confidence to output image.

---

### 4. Dataset Utilities (`dataset_utils.py`)

Convert between formats or split datasets:

```bash
# Convert classification ImageFolder to YOLO format
python dataset_utils.py --to-yolo --input train --output datasets/detection

# Split YOLO dataset into train/val/test
python dataset_utils.py --split --input datasets/detection
```

---

## Training Workflow

### Option A: Classification (Fast, Single-Part)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare model
python prepare_model.py --train-dir train --out models/resnet50_pretrained_head.pt

# 3. Train
python train.py --train-dir train --val-dir valid --epochs 10 --out models/best_model.pt

# 4. Infer
python infer.py test_image.jpg --model models/best_model.pt --topk 5
```

**Time**: ~1 hour (CPU), ~15 mins (GPU)
**Model size**: ~100 MB

---

### Option B: Detection (Comprehensive, Multi-Part)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate pseudo-labels
python weak_supervision.py --train-dir train --output datasets/detection

# 3. (Optional) Manually annotate or refine labels
#    Use Roboflow, Label Studio, or similar tools
#    Ensure YOLO format in datasets/detection/labels/

# 4. Train YOLOv8
python yolo_train.py --dataset datasets/detection --epochs 50 --batch-size 16 --model m

# 5. Infer
python yolo_infer.py test_image.jpg --model runs/detect/car_parts/weights/best.pt --visualize
```

**Time**: 
- Pseudo-label generation: ~30 mins (CPU)
- Training YOLOv8m: ~2-3 hours (GPU, 50 epochs)

**Model size**: ~50 MB (YOLOv8m)

---

### Option C: Hybrid (Best Results)

Use both pipelines:

```bash
# 1. Classification for quick, confident predictions
python infer.py image.jpg --model models/best_model.pt --topk 1

# 2. Detection for multi-part images
python yolo_infer.py image.jpg --model runs/detect/car_parts/weights/best.pt --topk 10
```

---

## Performance Metrics

### Classification (ResNet50)

Expected on validation set (10% split):
- **Top-1 Accuracy**: 85-92% (depends on data quality)
- **Top-5 Accuracy**: 98-99%
- **Inference time**: 10-20 ms per image (GPU), 50-100 ms (CPU)

### Detection (YOLOv8)

Expected on detection dataset:
- **mAP@50**: 0.75-0.85
- **mAP@50-95**: 0.50-0.65
- **Inference time**: 20-50 ms per image (GPU), 200-500 ms (CPU)

---

## Production Deployment

### On-Device (Mobile/Edge)

Convert YOLOv8 to ONNX or TensorRT:

```python
from ultralytics import YOLO
model = YOLO('runs/detect/car_parts/weights/best.pt')
model.export(format='onnx')  # creates best.onnx
# or
model.export(format='tflite')  # TensorFlow Lite
```

### Server / API

```python
from fastapi import FastAPI
from yolo_infer import load_yolo_model, predict_yolo

app = FastAPI()
model = load_yolo_model('runs/detect/car_parts/weights/best.pt')

@app.post("/detect")
def detect(image_file):
    detections = predict_yolo(image_file, model, conf=0.5)
    return detections
```

### Monitoring

Log predictions + ground truth to WandB for continuous improvement:

```python
import wandb
wandb.init(project='car-parts')
wandb.log({'detections': detections, 'image': image})
```

---

## Future Enhancements

1. **Ensemble**: Train multiple YOLOv8 sizes, average predictions
2. **Fine-tuning on edge cases**: Collect hard negatives, retrain
3. **Domain adaptation**: Transfer from automotive dataset to specific vehicles
4. **Real-time optimization**: Quantization (INT8, FP16), pruning
5. **3D localization**: From 2D boxes to 3D pose (using depth camera)
6. **Multi-modal**: Combine image + part textual description (CLIP)

---

## Files Summary

| File | Purpose |
|------|---------|
| `ontology.json` | 50 parts → 18 categories + synonyms |
| `ontology_utils.py` | Load/query ontology, enrich predictions |
| `prepare_model.py` | Build ResNet50 with part + category heads |
| `train.py` | Train classifier with dual loss + weighting |
| `infer.py` | Single-class classification inference |
| `weak_supervision.py` | Auto-generate YOLO labels from single-class images |
| `yolo_train.py` | Train YOLOv8 for detection |
| `yolo_infer.py` | Multi-part detection + visualization |
| `dataset_utils.py` | Convert/split datasets |
| `requirements.txt` | Dependencies |
| `README.md` | User-facing guide |

---

## Citation / References

- **ResNet**: He et al., "Deep Residual Learning for Image Recognition" (CVPR 2016)
- **YOLOv8**: Ultralytics official repo
- **Ontology Design**: Based on automotive part taxonomy
- **Weak Supervision**: CAM (Zhou et al., "Learning Deep Features for Discriminative Localization", CVPR 2016)

