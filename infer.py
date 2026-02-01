import os
import torch
import torchvision.transforms as transforms
from PIL import Image
from ontology_utils import load_ontology, enrich_predictions


def load_state(path):
    state = torch.load(path, map_location='cpu')
    class_names = state.get('class_names')
    num_classes = state.get('num_classes', len(class_names) if class_names else None)
    model = None
    ontology = state.get('ontology')
    if state.get('arch') == 'resnet50':
        import torchvision.models as models
        model = models.resnet50(pretrained=False)
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, num_classes)
        model.load_state_dict(state['state_dict'])
    return model, class_names, ontology


def predict(image_path, model_path, topk=5, device=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, class_names, ontology = load_state(model_path)
    model.to(device)
    model.eval()

    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    img = Image.open(image_path).convert('RGB')
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        probs = torch.nn.functional.softmax(out, dim=1)[0]
        topk_probs, topk_idx = torch.topk(probs, k=min(topk, len(probs)))

    results = [(class_names[i], float(topk_probs[idx])) for idx, i in enumerate(topk_idx.tolist())]
    if ontology:
        enriched = enrich_predictions(results, ontology)
        return enriched
    return [{'class': r[0], 'probability': r[1]} for r in results]


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('image')
    parser.add_argument('--model', default='models/resnet50_pretrained_head.pt')
    parser.add_argument('--topk', type=int, default=5)
    args = parser.parse_args()
    res = predict(args.image, args.model, topk=args.topk)
    for item in res:
        if isinstance(item, dict):
            print(f"{item.get('class')}	({item.get('category')}) : {item.get('probability'):.4f}")
        else:
            print(item)
