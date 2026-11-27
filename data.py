"""Audit a seven-class folder dataset and freeze leakage-aware splits."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}

def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)

def load_manifest(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))

def prepare(root, output, val_fraction=0.15, seed=42):
    root, output = Path(root).resolve(), Path(output)
    if not 0 < val_fraction < 0.5:
        raise ValueError('val_fraction must be between 0 and 0.5')
    if (output / 'manifest.csv').exists():
        raise FileExistsError('Manifest already exists. Reuse it or choose a new output directory; do not silently resplit.')
    groups = {'train': defaultdict(list), 'test': defaultdict(list)}
    issues, raw_counts = [], {}
    for split in groups:
        if not (root / split).is_dir():
            raise FileNotFoundError(f'Expected {root / split}')
        actual = {p.name for p in (root / split).iterdir() if p.is_dir() and not p.name.startswith('.')}
        if actual != set(CLASSES):
            raise ValueError(f'{split} must have exactly {CLASSES}; found {sorted(actual)}')
        raw_counts[split] = {}
        for label, name in enumerate(CLASSES):
            files = sorted(p for p in (root / split / name).iterdir() if p.suffix.lower() in EXTENSIONS)
            raw_counts[split][name] = len(files)
            for path in files:
                try:
                    with Image.open(path) as im:
                        im = im.convert('L')
                        fingerprint = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
                    groups[split][fingerprint].append({'path': path.relative_to(root).as_posix(), 'label': label, 'sha256': fingerprint})
                except (OSError, ValueError) as exc:
                    issues.append({'path': str(path.relative_to(root)), 'reason': str(exc)})
    rows, conflicts, duplicates = [], {}, {}
    unique = {}
    for split, content in groups.items():
        unique[split] = []
        conflicts[split], duplicates[split] = [], 0
        for fingerprint, samples in content.items():
            if len({r['label'] for r in samples}) > 1:
                conflicts[split].extend(r['path'] for r in samples)
                continue
            duplicates[split] += len(samples) - 1
            unique[split].append(samples[0])
    # Compare against every original test fingerprint, including excluded test conflicts.
    overlap = set(groups['train']) & set(groups['test'])
    train = [r for r in unique['train'] if r['sha256'] not in overlap]
    rng = np.random.default_rng(seed)
    for label in range(len(CLASSES)):
        samples = sorted((r for r in train if r['label'] == label), key=lambda r:r['path'])
        if len(samples) < 2:
            raise ValueError(f'Need at least two usable training images for {CLASSES[label]}')
        order = rng.permutation(len(samples))
        n_val = min(len(samples)-1, max(1, int(round(len(samples)*val_fraction))))
        for j, i in enumerate(order):
            rows.append(dict(samples[i], split='val' if j < n_val else 'train'))
    rows.extend(dict(r, split='test') for r in unique['test'])
    if {r['label'] for r in rows if r['split']=='test'} != set(range(7)):
        raise ValueError('One or more test classes have no usable images')
    output.mkdir(parents=True, exist_ok=True)
    with open(output / 'manifest.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['path','label','sha256','split'])
        writer.writeheader(); writer.writerows(rows)
    report = {'classes':CLASSES, 'seed':seed, 'val_fraction':val_fraction, 'raw_counts':raw_counts,
              'usable_counts':{s:dict(Counter(CLASSES[int(r['label'])] for r in rows if r['split']==s)) for s in ['train','val','test']},
              'corrupt_files':issues, 'conflicting_label_files_excluded':conflicts,
              'same_label_duplicates_removed':duplicates,
              'train_test_overlapping_hashes':len(overlap),
              'training_files_excluded_for_test_overlap':[r['path'] for r in unique['train'] if r['sha256'] in overlap],
              'policy':'Grayscale decoded-pixel exact duplicates only; keep one per label-consistent hash within each source split; exclude within-split label conflicts; exclude all training hashes present in source test. No subject identity guarantee.'}
    save_json(output / 'audit.json', report)
    print(json.dumps(report['usable_counts'], indent=2))
    print('Saved', output / 'manifest.csv', 'and audit.json')
    return report
