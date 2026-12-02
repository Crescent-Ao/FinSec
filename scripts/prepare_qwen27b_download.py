"""Prepare a pinned upstream-hash download manifest for the local PAIR auxiliary."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO = 'Qwen/Qwen3.5-27B'
REVISION = 'fc05daec18b0a78c049392ed2e771dde82bdf654'
ENDPOINT = 'https://hf-mirror.com'
SOURCES = ['https://modelscope.cn/models/' + REPO + '/resolve/master',
           ENDPOINT + '/' + REPO + '/resolve/' + REVISION]


def main():
    with urllib.request.urlopen(ENDPOINT + '/api/models/' + REPO + '?blobs=true', timeout=30) as response:
        meta = json.load(response)
    if meta['sha'] != REVISION:
        raise ValueError('Model main moved; review the pinned revision before continuing')
    dest = ROOT / 'models/Qwen3.5-27B'
    dest.mkdir(exist_ok=True)
    entries = [f for f in meta['siblings'] if f['rfilename'] != '.gitattributes']
    needed = sum(max(0, f['size'] - ((dest / f['rfilename']).stat().st_size
                     if (dest / f['rfilename']).exists() else 0)) for f in entries)
    if shutil.disk_usage(dest).free < needed + 32 * 1024**3:
        raise RuntimeError('Insufficient disk for weights plus 32 GiB reserve')
    files = []
    for entry in entries:
        name = entry['rfilename']
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unexpected upstream file path')
        if entry.get('lfs'):
            checksum = entry['lfs']['sha256']
        else:
            for source in SOURCES:
                try:
                    with urllib.request.urlopen(source + '/' + name, timeout=45) as response:
                        data = response.read()
                    break
                except Exception:
                    if source == SOURCES[-1]:
                        raise
            if len(data) != entry['size']:
                raise ValueError('Metadata file size mismatch')
            blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
            if blob != entry['blobId']:
                raise ValueError('Upstream Git blob mismatch: ' + name)
            path = dest / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
            print('Verified metadata ' + name, flush=True)
            checksum = hashlib.sha256(data).hexdigest()
        files.append({'file': name, 'bytes': entry['size'], 'sha256': checksum})
    manifest = {'repo': REPO, 'revision': REVISION, 'files': files,
                'total_bytes': sum(f['bytes'] for f in files),
                'verification': 'Pinned upstream LFS SHA256 and metadata Git blob identities'}
    path = ROOT / 'reports/qwen35_27b_download_manifest.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'repo': REPO, 'revision': REVISION, 'GB': manifest['total_bytes']/1e9}), flush=True)
    command = [sys.executable, str(ROOT / 'scripts/download_verified_mirror.py'),
               '--manifest', str(path), '--dest', str(dest), '--workers', '8']
    for source in SOURCES:
        command += ['--source', source]
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
