"""
YOLO Detection Training Script.

Trains YOLOv8 for multi-part car detection with ontology-aware fine-tuning.
Supports:
- Multi-label detection (multiple parts per image)
- Ontology-based category grouping
- Mixed precision training
- Learning rate scheduling
"""

import os
import json
import torch
from ultralytics import YOLO
from ontology_utils import load_ontology


def prepare_dataset_yaml(output_dir, class_names, ontology_path=None):
    """Create YOLO dataset.yaml file."""
    yaml_content = f"""path: {os.path.abspath(output_dir)}
train: images
val: images

nc: {len(class_names)}
names: {{{', '.join([f'{i}: {name}' for i, name in enumerate(class_names)])}}}
"""
    yaml_path = os.path.join(output_dir, 'dataset.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    print(f'Created {yaml_path}')
    return yaml_path


def train_yolo(
    dataset_yaml_path,
    epochs=50,
    batch_size=16,
    imgsz=640,
    model_size='m',
    device=None,
    patience=5,
    out_dir='runs/detect'
):
    """
    Train YOLOv8 model.
    
    Args:
        dataset_yaml_path: path to dataset.yaml
        epochs: number of training epochs
        batch_size: batch size
        imgsz: image size
        model_size: 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
        device: cuda device id or 'cpu'
        patience: early stopping patience
        out_dir: output directory
    """
    # Load model
    model_name = f'yolov8{model_size}.pt'
    model = YOLO(model_name)
    
    # Train
    results = model.train(
        data=dataset_yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        patience=patience,
        save=True,
        project=out_dir,
        name='car_parts',
        exist_ok=True,
        amp=True,  # Mixed precision
        mosaic=1.0,  # Data augmentation
        flipud=0.5,
        fliplr=0.5,
        degrees=10,
        translate=0.1,
        scale=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        perspective=0.0,
        warmup_epochs=3,
        warmup_momentum=0.8,
        box=7.5,  # Box loss gain
        cls=0.5,  # Class loss gain
        dfl=1.5,  # DFL loss gain
    )
    
    return model, results


def evaluate_yolo(model, dataset_yaml_path, imgsz=640, device=None):
    """Evaluate YOLOv8 model."""
    metrics = model.val(data=dataset_yaml_path, imgsz=imgsz, device=device)
    print(f'\nValidation Results:')
    print(f'mAP50: {metrics.box.map50:.4f}')
    print(f'mAP50-95: {metrics.box.map:.4f}')
    return metrics


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Train YOLOv8 for car part detection')
    parser.add_argument('--dataset', default='datasets/detection', help='Dataset directory')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    parser.add_argument('--model', default='m', help='Model size: n, s, m, l, x')
    parser.add_argument('--device', default=None, help='Device (e.g., 0 for GPU, cpu)')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--output', default='runs/detect', help='Output directory')
    args = parser.parse_args()
    
    # Load class names
    dataset_dir = args.dataset
    labels_dir = os.path.join(dataset_dir, 'labels')
    
    # Parse class names from first label file or use ontology
    ontology = load_ontology()
    if ontology and ontology.get('classes'):
        class_names = sorted(ontology['classes'].keys())
    else:
        class_names = sorted([d for d in os.listdir('train') if os.path.isdir(os.path.join('train', d))])
    
    print(f'Found {len(class_names)} classes')
    
    # Create dataset.yaml
    yaml_path = prepare_dataset_yaml(dataset_dir, class_names)
    
    # Train
    model, results = train_yolo(
        yaml_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        imgsz=args.imgsz,
        model_size=args.model,
        device=args.device,
        patience=args.patience,
        out_dir=args.output
    )
    
    print(f'Training complete. Model saved to {args.output}/car_parts/')
