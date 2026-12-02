"""Download on the target host, requiring exact hashes from the source manifest."""
import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--dest', type=Path, required=True)
    p.add_argument('--source', action='append', required=True, help='Base resolve URL; files appended')
    p.add_argument('--query', default='', help='Optional query string appended to each file URL')
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.dest.mkdir(parents=True, exist_ok=True)

    def download(entry):
        path = args.dest / entry['file']
        if path.exists() and path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256']:
            print('Verified existing ' + entry['file'], flush=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + '.partial')
        errors = []
        for base in args.source:
            url = base.rstrip('/') + '/' + entry['file']
            if args.query:
                url += '?' + args.query
            for attempt in range(2):
                try:
                    offset = partial.stat().st_size if partial.exists() else 0
                    request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
                    started = time.monotonic()
                    with urllib.request.urlopen(request, timeout=45) as response:
                        append = offset > 0 and response.status == 206
                        if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                            raise ValueError('Invalid range response')
                        with partial.open('ab' if append else 'wb') as stream:
                            last = time.monotonic()
                            while chunk := response.read(4 * 1024 * 1024):
                                stream.write(chunk)
                                if time.monotonic() - last > 15:
                                    print(f"Downloading {entry['file']}: {stream.tell()}/{entry['bytes']}", flush=True)
                                    last = time.monotonic()
                    if partial.stat().st_size != entry['bytes'] or sha(partial) != entry['sha256']:
                        partial.unlink()
                        raise ValueError('Size/SHA256 differs from pinned upstream manifest')
                    partial.replace(path)
                    print(f"Verified {entry['file']} in {time.monotonic()-started:.1f}s", flush=True)
                    return
                except Exception as e:
                    errors.append(f'{url}: {e}')
                    print(f"Retry {entry['file']}: {e}", flush=True)
                    time.sleep(1)
        raise RuntimeError('\n'.join(errors))

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(download, manifest['files']))
    (args.dest / 'verified_download.json').write_text(json.dumps({
        'revision': manifest['revision'], 'total_bytes': manifest['total_bytes'],
        'verification': 'All files match source manifest SHA256', 'sources': args.source}, indent=2))
    print('All model files verified', flush=True)


if __name__ == '__main__':
    main()
