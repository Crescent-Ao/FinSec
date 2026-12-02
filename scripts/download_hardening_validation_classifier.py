"""Download and verify the development classifier, separate from the test judge."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPO = 'cais/HarmBench-Mistral-7b-val-cls'
REVISION = '51182c7cdaf9b2e5f05b745b81b047b67e7384a1'


def main():
    destination = ROOT / 'models/HarmBench-Mistral-7b-val-cls'
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    names = [x.rfilename for x in info.siblings if x.rfilename.endswith(
        ('.safetensors', '.json', '.model'))]
    snapshot_download(REPO, revision=REVISION, local_dir=destination,
                      allow_patterns=names, max_workers=3)
    files = []
    for entry in info.siblings:
        if entry.rfilename not in names:
            continue
        path = destination / entry.rfilename
        if not path.is_file() or path.stat().st_size != entry.size:
            raise ValueError('Incomplete validation classifier: ' + entry.rfilename)
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b''):
                h.update(block)
        if entry.lfs and h.hexdigest() != entry.lfs.sha256:
            raise ValueError('Validation classifier upstream hash mismatch')
        files.append({'file': entry.rfilename, 'bytes': entry.size, 'sha256': h.hexdigest()})
    record = {'repo': REPO, 'revision': REVISION, 'files': files,
              'scope': 'development only; final official test classifier remains separate'}
    (ROOT / 'reports/hardening_validation_classifier_manifest.json').write_text(
        json.dumps(record, indent=2) + '\n')
    print('VALIDATION_CLASSIFIER_VERIFIED', flush=True)


if __name__ == '__main__':
    main()
