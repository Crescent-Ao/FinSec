"""Rebuild the retired Chinese splits locally and verify every frozen data hash."""
import json
import tempfile
from pathlib import Path

import prepare_distilled_finance as original


def main():
    root = original.ROOT
    frozen = root / 'reports/distilled_data_quality.json'
    manifest = json.loads(frozen.read_text())
    if original.sha(Path(original.__file__)) != manifest['preparation_script_sha256']:
        raise ValueError('The original data preparation script changed')
    old = Path(manifest['splits']['train']['records_path']).parent
    target = root / 'outputs' / old.name
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        workspace = Path(scratch)
        for name in ('models', 'evaluation_data'):
            (workspace/name).symlink_to(root/name, target_is_directory=True)
        (workspace/'reports').mkdir()
        (workspace/'reports/model_manifest.json').symlink_to(root/'reports/model_manifest.json')
        # The historical entry point publishes pointers. Direct all writes to
        # scratch while retaining the original read-only SOURCE and script path.
        original.ROOT = workspace
        original.DEST = workspace
        original.main()
        recovered = Path((workspace/'reports/latest_distilled_run.txt').read_text().strip())
        actual = json.loads((recovered/'manifest.json').read_text())
        for split, entry in actual['splits'].items():
            reference = manifest['splits'][split]
            if original.sha(recovered/f'{split}.records.jsonl') != reference['source_sha256']:
                raise ValueError(f'Frozen {split} records were not reproduced')
            if 'training_file_sha256' in reference and original.sha(recovered/f'{split}.jsonl') != reference['training_file_sha256']:
                raise ValueError(f'Frozen {split} training messages were not reproduced')
            entry['records_path'] = reference['records_path']
        if actual != manifest:
            raise ValueError('Reconstructed metadata differ from the archived manifest')
        for split, entry in actual['splits'].items():
            entry['records_path'] = str(target/f'{split}.records.jsonl')
        (recovered/'manifest.json').write_text(json.dumps(actual, ensure_ascii=False, indent=2))
        receipt = {'historical_directory': str(old), 'frozen_manifest_sha256': original.sha(frozen),
                   'scope': 'dataset-only mirror; all split bytes verified; paths relocated'}
        (recovered/'restoration.json').write_text(json.dumps(receipt, indent=2)+'\n')
        recovered.rename(target)
    print('Verified dataset mirror:', target)


if __name__ == '__main__':
    main()
