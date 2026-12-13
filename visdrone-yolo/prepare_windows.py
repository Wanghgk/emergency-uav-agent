"""Extract the supplied local archives once and convert using hard-linked images."""

from zipfile import ZipFile

from prepare_data import ROOT, prepare


def main():
    source = ROOT.parent / '数据集'
    output = ROOT / 'data/visdrone-person'
    if output.exists():
        print(f'Dataset already prepared: {output / "dataset.yaml"}')
        return
    for split in ('train', 'val'):
        name = f'VisDrone2019-DET-{split}'
        destination = source / name
        marker = destination / '.extracted-complete'
        if not marker.exists():
            with ZipFile(source / f'{name}.zip') as archive:
                for member in archive.infolist():
                    target = (source / member.filename).resolve()
                    if not target.is_relative_to(destination.resolve()):
                        raise ValueError(f'Unexpected archive member: {member.filename}')
                archive.extractall(source)
            marker.write_text('complete\n')
        print(f'Extracted: {destination}')
    print(prepare(source / 'VisDrone2019-DET-train',
                  source / 'VisDrone2019-DET-val', output))


if __name__ == '__main__':
    main()
