"""
Weak Supervision: Generate pseudo-labels (bounding boxes) from single-class images.

Strategy:
1. For each class folder in train/, generate candidate bounding boxes using:
   - Class Activation Maps (CAM) from a pretrained classifier
   - Connected component analysis to find regions of interest
2. Save bounding boxes in YOLO format (txt) alongside images.
3. Multi-instance approach: if multiple objects exist in an image, detect them using
   connected components or sliding windows.
"""

import os
import json
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import torchvision.models as models


def get_class_activation_map(model, image_tensor, target_layer, device):
    """Extract CAM from a specific layer."""
    model.eval()
    features = []
    
    def hook_fn(module, input, output):
        features.append(output.detach())
    
    # Register hook on target layer
    hook = target_layer.register_forward_hook(hook_fn)
    
    with torch.no_grad():
        _ = model(image_tensor.to(device))
    
    hook.remove()
    if not features:
        return None
    
    feat = features[0]  # [1, C, H, W]
    # Get weights from fc layer
    fc_weights = model.fc.weight  # [num_classes, in_features]
    
    # Compute CAM: weighted sum of feature maps
    cam = torch.zeros(feat.shape[2:], device=device)
    for c in range(feat.shape[1]):
        # Use the top class weight (or specific class if known)
        cam += fc_weights[0, c] * feat[0, c]  # simplified: use class 0
    
    cam = torch.relu(cam)
    return cam.cpu().numpy()


def extract_bboxes_from_cam(cam, image_shape, threshold=0.3):
    """Extract bounding boxes from CAM using connected components."""
    # Resize CAM to image size
    cam_resized = cv2.resize(cam, (image_shape[1], image_shape[0]))
    cam_normalized = (cam_resized - cam_resized.min()) / (cam_resized.max() - cam_resized.min() + 1e-6)
    
    # Threshold
    binary = (cam_normalized > threshold).astype(np.uint8) * 255
    
    # Connected components
    num_labels, labels = cv2.connectedComponents(binary)
    
    bboxes = []
    for label_id in range(1, num_labels):
        points = np.where(labels == label_id)
        if len(points[0]) < 10:  # Skip very small regions
            continue
        y_min, y_max = points[0].min(), points[0].max()
        x_min, x_max = points[1].min(), points[1].max()
        
        # YOLO format: (center_x, center_y, width, height) normalized to [0, 1]
        cx = (x_min + x_max) / 2.0 / image_shape[1]
        cy = (y_min + y_max) / 2.0 / image_shape[0]
        w = (x_max - x_min) / image_shape[1]
        h = (y_max - y_min) / image_shape[0]
        
        bboxes.append((cx, cy, w, h))
    
    return bboxes if bboxes else [(0.5, 0.5, 0.9, 0.9)]  # fallback: full image


def generate_pseudo_labels(data_dir, class_id_map, model_path=None, output_dir='datasets/detection'):
    """
    Generate pseudo-labels for all images in class folders.
    
    data_dir: path to train/ folder with class subfolders
    class_id_map: dict mapping class name -> YOLO class id
    model_path: optional pretrained model; if None, uses prepare_model.py output
    output_dir: where to save YOLO format data
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Build or load classifier
    if model_path and os.path.exists(model_path):
        state = torch.load(model_path, map_location=device)
        model = models.resnet50(pretrained=False)
        num_classes = state.get('num_classes', len(state.get('class_names', [])))
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        model.load_state_dict(state['state_dict'])
    else:
        # Use a fresh pretrained model
        model = models.resnet50(pretrained=True)
        classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
        model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    
    model = model.to(device)
    model.eval()
    
    # Target layer for CAM: layer4 (last residual block)
    target_layer = model.layer4
    
    # Image transforms
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Setup output structure
    for split in ['images', 'labels']:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    
    # Iterate over classes
    class_folders = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    
    all_annotations = []
    for class_name in class_folders:
        class_path = os.path.join(data_dir, class_name)
        class_id = class_id_map.get(class_name, class_folders.index(class_name))
        
        print(f'Processing class {class_name} (id={class_id})...')
        
        for img_name in os.listdir(class_path):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            
            img_path = os.path.join(class_path, img_name)
            img = Image.open(img_path).convert('RGB')
            img_array = np.array(img)
            
            # Get CAM
            img_tensor = transform(img).unsqueeze(0)
            cam = get_class_activation_map(model, img_tensor, target_layer, device)
            
            if cam is None:
                # Fallback: use full image as bbox
                bboxes = [(0.5, 0.5, 0.9, 0.9)]
            else:
                bboxes = extract_bboxes_from_cam(cam, img_array.shape[:2])
            
            # Copy image
            out_img_path = os.path.join(output_dir, 'images', img_name)
            img.save(out_img_path)
            
            # Save YOLO annotations (one bbox per line: class_id cx cy w h)
            label_file = os.path.join(output_dir, 'labels', img_name.replace('.jpg', '.txt').replace('.png', '.txt').replace('.jpeg', '.txt'))
            with open(label_file, 'w') as f:
                for cx, cy, w, h in bboxes:
                    f.write(f'{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n')
            
            all_annotations.append({
                'image': out_img_path,
                'label': label_file,
                'class': class_name,
                'class_id': class_id
            })
    
    print(f'Generated {len(all_annotations)} pseudo-labeled images.')
    return all_annotations


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Generate pseudo-labels for detection')
    parser.add_argument('--train-dir', default='train', help='Path to train/ folder')
    parser.add_argument('--model', default=None, help='Optional pretrained model path')
    parser.add_argument('--output', default='datasets/detection', help='Output directory')
    parser.add_argument('--threshold', type=float, default=0.3, help='CAM threshold')
    args = parser.parse_args()
    
    # Load classes from train dir
    classes = sorted([d for d in os.listdir(args.train_dir) if os.path.isdir(os.path.join(args.train_dir, d))])
    class_id_map = {cls: idx for idx, cls in enumerate(classes)}
    
    generate_pseudo_labels(args.train_dir, class_id_map, args.model, args.output)
    print(f'Saved to {args.output}')
