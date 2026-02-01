import os
import json
import torch
import torchvision.models as models

def get_classes(train_dir):
    classes = []
    for entry in sorted(os.listdir(train_dir)):
        path = os.path.join(train_dir, entry)
        if os.path.isdir(path):
            classes.append(entry)
    return classes

def build_and_save(train_dir, out_path):
    classes = get_classes(train_dir)
    num_classes = len(classes)
    if num_classes == 0:
        raise RuntimeError(f'No class folders found in {train_dir}')

    model = models.resnet50(pretrained=True)
    in_features = model.fc.in_features
    # part-level head
    model.fc = torch.nn.Linear(in_features, num_classes)

    # add category head based on ontology if available
    ont_path = os.path.join(os.path.dirname(__file__), 'ontology.json')
    category_names = None
    if os.path.exists(ont_path):
        try:
            with open(ont_path, 'r', encoding='utf-8') as f:
                ont = json.load(f)
            # derive ordered category list from ontology
            cat_set = {}
            for cls in classes:
                meta = ont.get('classes', {}).get(cls, {})
                cat = meta.get('category') or 'Unknown'
                cat_set[cat] = True
            category_names = sorted(cat_set.keys())
            num_cats = len(category_names)
            # attach category head to model so training can manage both heads
            model.category_fc = torch.nn.Linear(in_features, num_cats)
        except Exception:
            category_names = None
            model.category_fc = None
    else:
        model.category_fc = None

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    state = {
        'arch': 'resnet50',
        'num_classes': num_classes,
        'class_names': classes,
        'state_dict': model.state_dict(),
        'category_names': category_names,
    }
    # include ontology if available
    if os.path.exists(ont_path):
        try:
            with open(ont_path, 'r', encoding='utf-8') as f:
                state['ontology'] = json.load(f)
        except Exception:
            pass

    torch.save(state, out_path)
    print(f'Saved model state to {out_path} with {num_classes} classes')