import os
import time
import copy
import json
import torch
import torchvision
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, WeightedRandomSampler
from ontology_utils import load_ontology

def build_model(num_classes, freeze_backbone=True):
    model = torchvision.models.resnet50(pretrained=True)
    in_features = model.fc.in_features
    # keep backbone frozen optionally
    if freeze_backbone:
        for name, p in model.named_parameters():
            if not name.startswith('fc') and not name.startswith('category_fc'):
                p.requires_grad = False
    # part head
    model.fc = torch.nn.Linear(in_features, num_classes)
    # category head will be attached later if needed (prepare script may add it)
    if not hasattr(model, 'category_fc'):
        model.category_fc = None
    return model

def train(data_dir='train', val_dir='valid', epochs=5, batch_size=32, lr=1e-3,
          out='models/best_model.pt', freeze_backbone=True, use_amp=True):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1,0.1,0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_ds = ImageFolder(data_dir, transform=train_tf)
    val_ds = ImageFolder(val_dir, transform=val_tf)
    num_classes = len(train_ds.classes)

    # load ontology to map classes -> categories
    ontology = load_ontology()
    class_to_cat = {}
    category_list = []
    if ontology and ontology.get('classes'):
        cat_set = {}
        for cls in train_ds.classes:
            meta = ontology.get('classes', {}).get(cls, {})
            cat = meta.get('category') or 'Unknown'
            cat_set[cat] = True
        category_list = sorted(cat_set.keys())
        for idx, cls in enumerate(train_ds.classes):
            meta = ontology.get('classes', {}).get(cls, {})
            cat = meta.get('category') or 'Unknown'
            class_to_cat[idx] = category_list.index(cat)

    # compute class frequencies for weighting / sampler
    counts = [0] * num_classes
    for _, label in train_ds.imgs:
        counts[label] += 1
    total = float(sum(counts))
    class_weights = [ (total / c) if c>0 else 0.0 for c in counts ]
    sample_weights = [class_weights[label] for _, label in train_ds.imgs]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4)

    model = build_model(num_classes, freeze_backbone=freeze_backbone)
    # if ontology categories exist, attach category head
    if category_list:
        in_features = model.fc.in_features
        model.category_fc = torch.nn.Linear(in_features, len(category_list))
    model = model.to(device)

    # loss: part-level and optional category-level
    part_criterion = torch.nn.CrossEntropyLoss()
    cat_criterion = torch.nn.CrossEntropyLoss() if category_list else None

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=2, factor=0.5)

    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and torch.cuda.is_available())

    for epoch in range(epochs):
        since = time.time()
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp and torch.cuda.is_available()):
                parts_out = model(inputs)
                loss_part = part_criterion(parts_out, labels)
                loss = loss_part
                if cat_criterion is not None and model.category_fc is not None:
                    # compute features by forwarding through backbone manually
                    x = model.conv1(inputs)
                    x = model.bn1(x)
                    x = model.relu(x)
                    x = model.maxpool(x)
                    x = model.layer1(x)
                    x = model.layer2(x)
                    x = model.layer3(x)
                    x = model.layer4(x)
                    feat = model.avgpool(x)
                    feat = torch.flatten(feat, 1)
                    cat_out = model.category_fc(feat)
                    cat_labels = torch.tensor([class_to_cat[int(l)] for l in labels.cpu().tolist()], device=device)
                    loss_cat = cat_criterion(cat_out, cat_labels)
                    loss = loss + 0.3 * loss_cat

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            _, preds = torch.max(parts_out, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(train_ds)
        epoch_acc = running_corrects.double() / len(train_ds)

        # validation
        model.eval()
        val_running_corrects = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                val_running_corrects += torch.sum(preds == labels.data)

        val_acc = val_running_corrects.double() / len(val_ds)
        scheduler.step(val_acc)

        print(f'Epoch {epoch+1}/{epochs}  loss={epoch_loss:.4f} train_acc={epoch_acc:.4f} val_acc={val_acc:.4f} time={(time.time()-since):.1f}s')

        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())

    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_state = {'arch':'resnet50','class_names':train_ds.classes,'state_dict':best_model_wts}
    if category_list:
        save_state['category_names'] = category_list
    # include ontology if exists
    ont_path = os.path.join(os.path.dirname(__file__), 'ontology.json')
    if os.path.exists(ont_path):
        try:
            with open(ont_path, 'r', encoding='utf-8') as f:
                save_state['ontology'] = json.load(f)
        except Exception:
            pass

    torch.save(save_state, out)
    print(f'Saved best model to {out} (val_acc={best_acc:.4f})')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-dir', default='train')
    parser.add_argument('--val-dir', default='valid')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--out', default='models/best_model.pt')
    parser.add_argument('--no-amp', dest='no_amp', action='store_true', help='Disable mixed precision')
    parser.add_argument('--no-freeze', dest='no_freeze', action='store_true', help='Do not freeze backbone')
    args = parser.parse_args()
    train(data_dir=args.train_dir, val_dir=args.val_dir, epochs=args.epochs,
          batch_size=args.batch_size, lr=args.lr, out=args.out,
          freeze_backbone=(not args.no_freeze), use_amp=(not args.no_amp))