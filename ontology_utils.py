import json
import os


def load_ontology(path=None):
    path = path or os.path.join(os.path.dirname(__file__), 'ontology.json')
    if not os.path.exists(path):
        return {'classes': {}, 'categories': {}}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_class_meta(ontology, class_name):
    return ontology.get('classes', {}).get(class_name, {})


def enrich_predictions(preds, ontology):
    # preds: list of (class_name, prob)
    enriched = []
    for cls, prob in preds:
        meta = get_class_meta(ontology, cls)
        enriched.append({
            'class': cls,
            'probability': prob,
            'category': meta.get('category'),
            'synonyms': meta.get('synonyms', [])
        })
    return enriched
