"""
Evaluation and Metrics for Classification and Detection Models.

Compute:
- Per-class precision/recall/F1
- Confusion matrix
- Ontology-aware category metrics
- Visualization (confusion matrix, ROC curves)
"""

import os
import json
import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix, classification_report, precision_recall_curve,
    average_precision_score, accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from ontology_utils import load_ontology


def evaluate_classifier(model_path, val_dir, class_names, device=None):
    """
    Evaluate classification model on validation set.
    
    Returns:
    {
        'accuracy': float,
        'per_class_metrics': {class_name: {precision, recall, f1}},
        'confusion_matrix': np.ndarray,
        'category_metrics': {category: {precision, recall, f1}}
    }
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    import torchvision.models as models
    from torchvision import transforms
    from torchvision.datasets import ImageFolder
    from torch.utils.data import DataLoader
    
    state = torch.load(model_path, map_location=device)
    model = models.resnet50(pretrained=False)
    num_classes = state.get('num_classes', len(class_names))
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    if hasattr(model, 'category_fc') and state.get('category_names'):
        model.category_fc = torch.nn.Linear(model.fc.in_features, len(state['category_names']))
    model.load_state_dict(state['state_dict'])
    model = model.to(device)
    model.eval()
    
    # Data loader
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_ds = ImageFolder(val_dir, transform=transform)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4)
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    
    results = {
        'accuracy': accuracy,
        'per_class_metrics': {class_names[i]: report[str(i)] for i in range(len(class_names))},
        'confusion_matrix': cm.tolist()
    }
    
    # Ontology-aware metrics
    ontology = load_ontology()
    if ontology and ontology.get('classes'):
        category_preds = {}
        category_labels = {}
        for idx, (pred, label) in enumerate(zip(all_preds, all_labels)):
            pred_class = class_names[pred]
            true_class = class_names[label]
            pred_cat = ontology['classes'].get(pred_class, {}).get('category', 'Unknown')
            true_cat = ontology['classes'].get(true_class, {}).get('category', 'Unknown')
            
            if true_cat not in category_labels:
                category_labels[true_cat] = []
                category_preds[true_cat] = []
            category_labels[true_cat].append(true_cat)
            category_preds[true_cat].append(pred_cat)
        
        cat_report = classification_report(
            [l[0] for l in category_labels.values()],
            [p[0] for p in category_preds.values()],
            output_dict=True
        )
        results['category_metrics'] = {k: v for k, v in cat_report.items() if k not in ['accuracy', 'macro avg', 'weighted avg']}
    
    return results


def evaluate_detector(model_path, test_dir, conf=0.5):
    """
    Evaluate YOLOv8 detector on test set.
    
    Assumes test_dir has YOLO format (images/ and labels/).
    Returns: mAP, per-class AP, etc.
    """
    from ultralytics import YOLO
    
    model = YOLO(model_path)
    metrics = model.val(data=test_dir, conf=conf)
    
    return {
        'mAP50': float(metrics.box.map50),
        'mAP50_95': float(metrics.box.map),
        'precision': float(metrics.box.mp),
        'recall': float(metrics.box.mr),
        'per_class_ap': {
            model.names[i]: float(metrics.box.ap_class_index[i])
            for i in range(len(model.names))
        }
    }


def plot_confusion_matrix(cm, class_names, output_path='confusion_matrix.png'):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    print(f'Saved confusion matrix to {output_path}')
    plt.close()


def plot_precision_recall(y_true, y_scores, class_names, output_path='precision_recall.png'):
    """Plot precision-recall curves."""
    n_classes = len(class_names)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i in range(min(n_classes, 6)):
        y_true_binary = (y_true == i).astype(int)
        y_scores_binary = y_scores[:, i]
        
        precision, recall, _ = precision_recall_curve(y_true_binary, y_scores_binary)
        ap = average_precision_score(y_true_binary, y_scores_binary)
        
        axes[i].plot(recall, precision, label=f'AP={ap:.3f}')
        axes[i].set_xlabel('Recall')
        axes[i].set_ylabel('Precision')
        axes[i].set_title(class_names[i])
        axes[i].legend()
        axes[i].grid()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    print(f'Saved precision-recall curves to {output_path}')
    plt.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate models')
    parser.add_argument('--classifier', help='Path to classifier model')
    parser.add_argument('--detector', help='Path to detector model')
    parser.add_argument('--val-dir', help='Validation directory (for classifier)')
    parser.add_argument('--test-dir', help='Test directory (for detector)')
    parser.add_argument('--output', default='eval_results.json', help='Output JSON file')
    
    args = parser.parse_args()
    
    results = {}
    
    if args.classifier and args.val_dir:
        from torchvision.datasets import ImageFolder
        val_ds = ImageFolder(args.val_dir)
        class_names = val_ds.classes
        print(f'Evaluating classifier on {len(class_names)} classes...')
        results['classifier'] = evaluate_classifier(args.classifier, args.val_dir, class_names)
        print(f"Accuracy: {results['classifier']['accuracy']:.4f}")
    
    if args.detector and args.test_dir:
        print('Evaluating detector...')
        results['detector'] = evaluate_detector(args.detector, args.test_dir)
        print(f"mAP50: {results['detector']['mAP50']:.4f}")
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Saved evaluation results to {args.output}')
