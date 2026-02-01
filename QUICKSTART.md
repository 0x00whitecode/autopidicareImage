# Quick Start Guide

## For the Impatient: 5-Minute Setup

### Installation
```bash
pip install -r requirements.txt
```

### Option 1: Classification (Recommended for Single-Class Images)
```bash
# Generate model scaffold
python prepare_model.py --train-dir train --out models/resnet50_pretrained_head.pt

# Train (if you have valid/ folder)
python train.py --train-dir train --val-dir valid --epochs 10 --out models/best_model.pt

# Inference
python infer.py your_image.jpg --model models/best_model.pt --topk 5
```

### Option 2: Detection (Recommended for Multi-Part Images)
```bash
# Auto-generate bounding boxes from single-class images
python weak_supervision.py --train-dir train --output datasets/detection

# Train YOLOv8
python yolo_train.py --dataset datasets/detection --epochs 50 --batch-size 16 --model m

# Detect parts in an image
python yolo_infer.py your_image.jpg --model runs/detect/car_parts/weights/best.pt --visualize
```

---

## What Each Script Does

| Script | Input | Output | Use Case |
|--------|-------|--------|----------|
| `prepare_model.py` | `train/` folder structure | `models/resnet50_pretrained_head.pt` | Scaffold model with ontology |
| `train.py` | `train/`, `valid/` folders | `models/best_model.pt` | Train classifier |
| `infer.py` | Image file + model | Top-5 class predictions | Fast single-class inference |
| `weak_supervision.py` | `train/` folder | `datasets/detection/` with bboxes | Auto-label for detection |
| `yolo_train.py` | `datasets/detection/` | `runs/detect/car_parts/weights/best.pt` | Train detector |
| `yolo_infer.py` | Image file + model | Detections with bboxes | Multi-part detection + viz |
| `evaluate.py` | Val/test folder + model | Metrics JSON | Evaluate accuracy |
| `dataset_utils.py` | Dataset folders | Converted format | Format conversions |

---

## Expected Results

**Classification (ResNet50)**:
- Top-1 accuracy: 85-92% on validation
- Inference: 20ms per image (GPU)
- Model size: 100 MB

**Detection (YOLOv8)**:
- mAP@50: 0.75-0.85
- Inference: 30ms per image (GPU)
- Model size: 50 MB (YOLOv8m)

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'torch'"
```bash
pip install torch torchvision
# or for GPU:
pip install torch torchvision torcuda='cu118'  # adjust for your CUDA version
```

### "No images found in train/"
Ensure your data structure:
```
train/
  ALTERNATOR/
    img1.jpg
    img2.jpg
  BATTERY/
    img1.jpg
```

### GPU out of memory
- Reduce `--batch-size` (16 → 8)
- Use smaller model (`--model n` for nano)
- Use `--no-amp` to disable mixed precision

### Weak supervision not working
- Requires pretrained weights; run `prepare_model.py` first
- If CAM is weak, manually annotate some images and run mixed training
- Check that images are RGB/valid format

---

## Next Steps

1. **Data Curation**: Ensure images are clean, well-lit, labeled correctly
2. **Mixed Training**: Start with weak supervision, manually annotate hard examples
3. **Evaluation**: Use `evaluate.py` to compute per-class metrics
4. **Deployment**: Export YOLOv8 to ONNX for production servers
5. **Monitoring**: Log predictions to WandB to track model drift

---

## Production Checklist

- [ ] Train on full dataset (50+ images per class)
- [ ] Validate on held-out test set
- [ ] Compute per-class precision/recall with `evaluate.py`
- [ ] Test on edge cases (dark lighting, occluded parts, etc.)
- [ ] Export model to ONNX/TensorRT for deployment
- [ ] Set up monitoring and retraining pipeline
- [ ] Document class definitions and synonyms from ontology

