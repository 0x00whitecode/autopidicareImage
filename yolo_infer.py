"""
YOLO Detection Inference Script.

Performs inference on images, returning multiple detections per image with:
- Bounding box coordinates
- Class names and probabilities
- Ontology-enriched category labels
"""

import os
import torch
import cv2
import numpy as np
from ultralytics import YOLO
from ontology_utils import load_ontology, get_class_meta


def load_yolo_model(model_path, device=None):
    """Load trained YOLOv8 model."""
    model = YOLO(model_path)
    if device:
        model.to(device)
    return model


def predict_yolo(image_path, model, conf=0.5, iou=0.45, topk=None):
    """
    Run inference on an image.
    
    Returns list of detections with enriched metadata:
    [
        {
            'bbox': [x1, y1, x2, y2],  # pixel coordinates
            'bbox_norm': [cx, cy, w, h],  # normalized YOLO format
            'class_id': int,
            'class_name': str,
            'confidence': float,
            'category': str (from ontology),
            'synonyms': list (from ontology)
        },
        ...
    ]
    """
    results = model.predict(image_path, conf=conf, iou=iou)
    
    if not results:
        return []
    
    result = results[0]
    detections = []
    
    # Load ontology for enrichment
    ontology = load_ontology()
    class_names = result.names  # dict: {id: name}
    
    for box in result.boxes:
        # Extract box data
        xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2] in pixels
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = class_names.get(cls_id, f'class_{cls_id}')
        
        # Normalize YOLO format
        img_h, img_w = result.orig_img.shape[:2]
        cx = ((xyxy[0] + xyxy[2]) / 2) / img_w
        cy = ((xyxy[1] + xyxy[3]) / 2) / img_h
        w = (xyxy[2] - xyxy[0]) / img_w
        h = (xyxy[3] - xyxy[1]) / img_h
        
        # Ontology enrichment
        meta = get_class_meta(ontology, cls_name)
        
        detection = {
            'bbox': xyxy,
            'bbox_norm': [cx, cy, w, h],
            'class_id': cls_id,
            'class_name': cls_name,
            'confidence': conf,
            'category': meta.get('category'),
            'synonyms': meta.get('synonyms', [])
        }
        detections.append(detection)
    
    # Sort by confidence
    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    
    if topk:
        detections = detections[:topk]
    
    return detections


def visualize_detections(image_path, detections, output_path=None):
    """Draw bounding boxes on image."""
    img = cv2.imread(image_path)
    
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det['bbox']]
        conf = det['confidence']
        cls_name = det['class_name']
        cat = det.get('category', 'Unknown')
        
        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw label
        label = f'{cls_name} ({cat}) {conf:.2f}'
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    if output_path:
        cv2.imwrite(output_path, img)
        print(f'Saved visualization to {output_path}')
    
    return img


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='YOLO detection inference')
    parser.add_argument('image', help='Path to input image')
    parser.add_argument('--model', default='runs/detect/car_parts/weights/best.pt', help='Model path')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='IOU threshold for NMS')
    parser.add_argument('--topk', type=int, default=None, help='Top-K detections to return')
    parser.add_argument('--visualize', action='store_true', help='Visualize detections')
    parser.add_argument('--output', default=None, help='Output image path for visualization')
    args = parser.parse_args()
    
    # Load model
    if not os.path.exists(args.model):
        print(f'Model not found at {args.model}')
        print('Train with: python yolo_train.py')
        exit(1)
    
    model = load_yolo_model(args.model)
    
    # Infer
    detections = predict_yolo(args.image, model, conf=args.conf, iou=args.iou, topk=args.topk)
    
    # Print results
    print(f'\n=== Detections for {args.image} ===')
    if not detections:
        print('No detections.')
    else:
        for i, det in enumerate(detections, 1):
            print(f'\n{i}. {det["class_name"]} ({det["category"]})')
            print(f'   Confidence: {det["confidence"]:.4f}')
            print(f'   BBox (pixels): {det["bbox"]}')
            print(f'   BBox (normalized): {det["bbox_norm"]}')
            if det['synonyms']:
                print(f'   Synonyms: {", ".join(det["synonyms"])}')
    
    # Visualize if requested
    if args.visualize:
        out_path = args.output or 'detection_output.jpg'
        visualize_detections(args.image, detections, out_path)
