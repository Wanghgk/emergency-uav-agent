"""Convert local VisDrone DET annotations; never download or modify source data."""

import argparse
import filecmp
import json
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / '数据集' if os.name == 'nt' else Path('/data/home/whg/datasets/VisDrone')


def inspect_images(source):
    """Skip only unlabelled numbered copies byte-identical to a labelled original."""
    images = sorted(p for p in (source / 'images').iterdir()
                    if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if not images:
        raise ValueError(f'No images in {source}')
    accepted, skipped, missing = [], [], []
    for image in images:
        annotation = source / 'annotations' / f'{image.stem}.txt'
        if annotation.is_file():
            accepted.append(image)
            continue
        match = re.fullmatch(r'(.+?)\s*\([1-9][0-9]*\)', image.stem)
        if match:
            original = image.with_name(match[1].rstrip() + image.suffix)
            original_annotation = source / 'annotations' / f'{original.stem}.txt'
            if (original.is_file() and original_annotation.is_file()
                    and filecmp.cmp(image, original, shallow=False)):
                skipped.append({'image': str(image), 'original': str(original)})
                continue
        missing.append(str(annotation))
    if len({p.stem for p in accepted}) != len(accepted):
        raise ValueError(f'Duplicate image stems in {source}')
    return accepted, skipped, missing


def convert_rows(text, width, height):
    """VisDrone pixel xywh -> normalized YOLO xywh; merge categories 1 and 2."""
    labels = []
    stats = Counter()
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.strip().rstrip(',').split(',')
        try:
            if len(fields) != 8:
                raise ValueError('expected 8 columns')
            x, y, w, h = map(float, fields[:4])
            score, category, truncation, occlusion = map(int, fields[4:])
            if not all(math.isfinite(v) for v in (x, y, w, h)):
                raise ValueError('non-finite box')
            if category not in range(12) or score not in (0, 1):
                raise ValueError('invalid category or annotation score')
            if truncation not in (0, 1, 2) or occlusion not in (0, 1, 2):
                raise ValueError('invalid visibility attributes')
        except ValueError as exc:
            raise ValueError(f'line {line_no}: {exc}') from exc
        if score == 0 or category in (0, 11):
            stats['ignored'] += 1
            continue
        if category not in (1, 2):
            stats['other_classes'] += 1
            continue
        left, top = max(0.0, x), max(0.0, y)
        right, bottom = min(float(width), x + w), min(float(height), y + h)
        if w <= 0 or h <= 0 or right <= left or bottom <= top:
            stats['invalid_person_boxes'] += 1
            continue
        labels.append(
            f'0 {(left + right) / (2 * width):.8f} '
            f'{(top + bottom) / (2 * height):.8f} '
            f'{(right - left) / width:.8f} {(bottom - top) / height:.8f}'
        )
        stats[f'category_{category}'] += 1
        stats['persons'] += 1
    return labels, stats


def prepare(train, val, output, copy_images=False):
    train, val, output = (Path(p).resolve() for p in (train, val, output))
    if train == val:
        raise ValueError('train and val must be separate source directories')
    for source in (train, val):
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError('output and source directories must not contain one another')
        for folder in ('images', 'annotations'):
            if not (source / folder).is_dir():
                raise FileNotFoundError(source / folder)
    if output.exists():
        raise FileExistsError(f'{output} already exists; use a new --output directory')
    inspected = {split: inspect_images(source)
                 for split, source in (('train', train), ('val', val))}
    missing = [path for _, _, paths in inspected.values() for path in paths]
    if missing:
        raise ValueError(
            f'Missing annotations for {len(missing)} images (not verified duplicates):\n'
            + '\n'.join(missing)
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {'class_mapping': {'1': 0, '2': 0}, 'splits': {}}
    # Staging ensures failed conversion cannot be mistaken for a complete dataset.
    with tempfile.TemporaryDirectory(prefix='.visdrone-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'dataset'
        for split, source in (('train', train), ('val', val)):
            images, skipped, _ = inspected[split]
            image_dir = stage / 'images' / split
            label_dir = stage / 'labels' / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            stats = Counter()
            for image in images:
                annotation = source / 'annotations' / f'{image.stem}.txt'
                with Image.open(image) as picture:
                    width, height = picture.size
                    picture.verify()
                try:
                    labels, counts = convert_rows(annotation.read_text(), width, height)
                except (ValueError, FileNotFoundError) as exc:
                    raise ValueError(f'{annotation}: {exc}') from exc
                stats.update(counts)
                stats['images'] += 1
                stats['empty_images'] += int(not labels)
                (label_dir / f'{image.stem}.txt').write_text(
                    '\n'.join(labels) + ('\n' if labels else ''), encoding='utf-8'
                )
                destination = image_dir / image.name
                if copy_images:
                    shutil.copy2(image, destination)
                else:
                    try:
                        destination.hardlink_to(image)
                    except OSError:
                        destination.symlink_to(image)
            if not stats['persons']:
                raise ValueError(f'{split} contains no valid persons')
            report['splits'][split] = {
                'source': str(source), **dict(stats),
                'skipped_duplicate_count': len(skipped), 'skipped_duplicates': skipped,
            }
        config = {'path': output.as_posix(), 'train': 'images/train',
                  'val': 'images/val', 'names': {0: 'person'}}
        (stage / 'dataset.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
        (stage / 'conversion_report.json').write_text(
            json.dumps(report, indent=2), encoding='utf-8'
        )
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=SOURCE / 'VisDrone2019-DET-train')
    parser.add_argument('--val', type=Path, default=SOURCE / 'VisDrone2019-DET-val')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/visdrone-person')
    parser.add_argument('--copy-images', action='store_true', help='Copy instead of symlink')
    args = parser.parse_args()
    print(json.dumps(prepare(args.train, args.val, args.output, args.copy_images), indent=2))


if __name__ == '__main__':
    main()
