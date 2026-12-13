import json
import shutil

import pytest
import yaml
from PIL import Image

from prepare_data import convert_rows, prepare


def test_merge_clip_keep_tiny_and_heavy_occlusion():
    labels, stats = convert_rows(
        '-10,10,30,20,1,1,0,2\n50,50,1,1,1,2,1,0\n'
        '0,0,10,10,0,1,0,0\n0,0,100,100,0,0,0,0\n'
        '0,0,10,10,1,11,0,0\n0,0,10,10,1,4,0,0\n'
        '200,200,10,10,1,1,0,0', 100, 100
    )
    assert labels[0] == '0 0.10000000 0.20000000 0.20000000 0.20000000'
    assert labels[1] == '0 0.50500000 0.50500000 0.01000000 0.01000000'
    assert stats['persons'] == 2
    assert stats['ignored'] == 3
    assert stats['invalid_person_boxes'] == 1


@pytest.mark.parametrize('row', ['1,2,3', 'nan,0,2,2,1,1,0,0',
                                     '0,0,2,2,1,12,0,0'])
def test_malformed_rows_fail_with_line_number(row):
    with pytest.raises(ValueError, match='line 1'):
        convert_rows(row, 100, 100)


def make_split(path):
    (path / 'images').mkdir(parents=True)
    (path / 'annotations').mkdir()
    for name, row in [('person', '10,20,20,40,1,1,0,2'),
                      ('background', '10,20,20,40,1,4,0,0')]:
        Image.new('RGB', (100, 100)).save(path / 'images' / f'{name}.jpg')
        (path / 'annotations' / f'{name}.txt').write_text(row)


def test_full_conversion_preserves_sources_and_split(tmp_path):
    train, val, output = (tmp_path / name for name in ('train', 'val', 'out'))
    make_split(train)
    make_split(val)
    original = (train / 'annotations/person.txt').read_bytes()
    prepare(train, val, output, copy_images=True)
    config = yaml.safe_load((output / 'dataset.yaml').read_text())
    assert config['path'] == output.as_posix()
    assert config['names'] == {0: 'person'}
    assert (output / 'labels/train/background.txt').read_text() == ''
    assert (output / 'images/val/person.jpg').is_file()
    assert (train / 'annotations/person.txt').read_bytes() == original
    report = json.loads((output / 'conversion_report.json').read_text())
    assert report['splits']['train']['persons'] == 1
    assert report['splits']['val']['empty_images'] == 1
    with pytest.raises(FileExistsError):
        prepare(train, val, output, copy_images=True)


def test_missing_label_does_not_publish_partial_dataset(tmp_path):
    train, val, output = (tmp_path / name for name in ('train', 'val', 'out'))
    make_split(train)
    make_split(val)
    (val / 'annotations/person.txt').unlink()
    with pytest.raises(ValueError, match='person.txt'):
        prepare(train, val, output, copy_images=True)
    assert not output.exists()
    assert not list(tmp_path.glob('.visdrone-*'))


def test_source_output_overlap_rejected(tmp_path):
    with pytest.raises(ValueError, match='contain one another'):
        prepare(tmp_path / 'train', tmp_path / 'val', tmp_path)


def test_verified_numbered_copies_skipped_without_source_changes(tmp_path):
    train, val, output = (tmp_path / name for name in ('train', 'val', 'out'))
    make_split(train)
    make_split(val)
    for name in ('person(1).jpg', 'person (2).jpg'):
        shutil.copy2(val / 'images/person.jpg', val / 'images' / name)
    report = prepare(train, val, output, copy_images=True)
    assert report['splits']['val']['skipped_duplicate_count'] == 2
    assert report['splits']['val']['images'] == 2
    assert (val / 'images/person(1).jpg').exists()
    assert not (output / 'images/val/person(1).jpg').exists()


def test_different_numbered_image_and_orphans_all_reported(tmp_path):
    train, val, output = (tmp_path / name for name in ('train', 'val', 'out'))
    make_split(train)
    make_split(val)
    Image.new('RGB', (100, 100), 'red').save(val / 'images/person(1).jpg')
    shutil.copy2(train / 'images/person.jpg', train / 'images/orphan.jpg')
    with pytest.raises(ValueError) as caught:
        prepare(train, val, output, copy_images=True)
    assert 'person(1).txt' in str(caught.value)
    assert 'orphan.txt' in str(caught.value)
    assert not output.exists()


def test_numbered_image_with_own_annotation_is_retained(tmp_path):
    train, val, output = (tmp_path / name for name in ('train', 'val', 'out'))
    make_split(train)
    make_split(val)
    shutil.copy2(val / 'images/person.jpg', val / 'images/person(1).jpg')
    shutil.copy2(val / 'annotations/person.txt', val / 'annotations/person(1).txt')
    report = prepare(train, val, output, copy_images=True)
    assert report['splits']['val']['skipped_duplicate_count'] == 0
    assert report['splits']['val']['persons'] == 2
