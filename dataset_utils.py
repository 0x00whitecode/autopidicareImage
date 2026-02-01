"""
Dataset Conversion Utilities.

Convert between classification (ImageFolder) and detection (YOLO) formats.
"""

import os
import shutil
from pathlib import Path


def imagefolders_to_yolo(classification_dir, output_dir):
    """
    Convert classification ImageFolder structure to YOLO detection format.
    
    Assumes all files are single-object images.
    Creates one bbox per image covering ~90% of the image area.
    
    Input structure:
        classification_dir/
          class1/
            img1.jpg
          class2/
            img2.jpg
    
    Output structure:
        output_dir/
          images/
            img1.jpg
            img2.jpg
          labels/
            img1.txt (format: "class_id cx cy w h" normalized)
    """
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)
    
    class_id_map = {}
    class_id = 0
    
    for class_name in sorted(os.listdir(classification_dir)):
        class_path = os.path.join(classification_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        
        class_id_map[class_name] = class_id
        
        for img_name in os.listdir(class_path):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            
            img_path = os.path.join(class_path, img_name)
            out_img_path = os.path.join(output_dir, 'images', img_name)
            
            # Copy image
            shutil.copy(img_path, out_img_path)
            
            # Create label: single bbox covering 90% of image
            # Format: class_id cx cy w h (all normalized to [0, 1])
            label_file = out_img_path.replace('.jpg', '.txt').replace('.png', '.txt').replace('.jpeg', '.txt')
            with open(label_file, 'w') as f:
                # Centered bbox, 90% coverage
                cx, cy, w, h = 0.5, 0.5, 0.9, 0.9
                f.write(f'{class_id} {cx} {cy} {w} {h}\n')
        
        print(f'Converted class {class_name} (id={class_id}): {len(os.listdir(class_path))} images')
        class_id += 1
    
    # Create dataset.yaml
    yaml_content = f"""path: {os.path.abspath(output_dir)}
train: images
val: images

nc: {class_id}
names: {{{', '.join([f'{v}: {k}' for k, v in sorted(class_id_map.items(), key=lambda x: x[1])])}}}
"""
    yaml_path = os.path.join(output_dir, 'dataset.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f'\nConverted to YOLO format: {output_dir}')
    print(f'Created dataset.yaml with {class_id} classes')
    return class_id_map


def split_yolo_dataset(dataset_dir, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    Split YOLO dataset into train/val/test.
    
    Input:
        dataset_dir/
          images/
            img1.jpg
          labels/
            img1.txt
    
    Output:
        dataset_dir/
          images/
            train/
            val/
            test/
          labels/
            train/
            val/
            test/
    """
    import random
    
    images_dir = os.path.join(dataset_dir, 'images')
    labels_dir = os.path.join(dataset_dir, 'labels')
    
    # Get all images
    img_files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    img_files.sort()
    
    # Shuffle and split
    random.shuffle(img_files)
    n = len(img_files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    
    train_files = img_files[:n_train]
    val_files = img_files[n_train:n_train+n_val]
    test_files = img_files[n_train+n_val:]
    
    # Create split directories
    for split in ['train', 'val', 'test']:
        for subdir in ['images', 'labels']:
            os.makedirs(os.path.join(dataset_dir, subdir, split), exist_ok=True)
    
    # Move files
    for split, files in [('train', train_files), ('val', val_files), ('test', test_files)]:
        for f in files:
            # Image
            src = os.path.join(images_dir, f)
            dst = os.path.join(dataset_dir, 'images', split, f)
            shutil.move(src, dst)
            
            # Label
            label_f = f.replace('.jpg', '.txt').replace('.png', '.txt').replace('.jpeg', '.txt')
            src_label = os.path.join(labels_dir, label_f)
            dst_label = os.path.join(dataset_dir, 'labels', split, label_f)
            if os.path.exists(src_label):
                shutil.move(src_label, dst_label)
    
    print(f'Split dataset:')
    print(f'  Train: {len(train_files)} images')
    print(f'  Val:   {len(val_files)} images')
    print(f'  Test:  {len(test_files)} images')
    
    # Update dataset.yaml
    yaml_content = f"""path: {os.path.abspath(dataset_dir)}
train: images/train
val: images/val
test: images/test

nc: {len([d for d in os.listdir(os.path.join(dataset_dir, 'images')) if d not in ['train', 'val', 'test']])}
names: [list your class names here]
"""
    yaml_path = os.path.join(dataset_dir, 'dataset.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Dataset conversion utilities')
    parser.add_argument('--to-yolo', action='store_true', help='Convert ImageFolder to YOLO format')
    parser.add_argument('--split', action='store_true', help='Split YOLO dataset into train/val/test')
    parser.add_argument('--input', required=True, help='Input directory')
    parser.add_argument('--output', help='Output directory (required for --to-yolo)')
    parser.add_argument('--train-ratio', type=float, default=0.8, help='Train ratio')
    parser.add_argument('--val-ratio', type=float, default=0.1, help='Val ratio')
    
    args = parser.parse_args()
    
    if args.to_yolo:
        if not args.output:
            print('--output is required for --to-yolo')
            exit(1)
        imagefolders_to_yolo(args.input, args.output)
    elif args.split:
        split_yolo_dataset(args.input, args.train_ratio, args.val_ratio)
    else:
        parser.print_help()
