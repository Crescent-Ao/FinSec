"""Restore isolated Academic references from the verified deployment bundle."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    manifest=json.loads((ROOT/'reports/fineval_guard_manifest.json').read_text())
    destination=ROOT/'evaluation_data/FinEval/academic'
    bundle=ROOT/'exports/fineval_academic_reference.zip'
    with zipfile.ZipFile(bundle) as archive:
        for record in manifest['csv_files']:
            path=Path(record['file'])
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe reference path')
            content=archive.read(record['file'])
            if len(content)!=record['bytes'] or hashlib.sha256(content).hexdigest()!=record['sha256']:
                raise ValueError('Reference bundle checksum mismatch: '+record['file'])
            target=destination/path
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=record['sha256']:
                raise ValueError('Existing reference differs; preserve it and restore to a fresh project')
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(content)
    (destination.parent/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f"Restored and verified {len(manifest['csv_files'])} isolated FinEval CSV files")


if __name__=='__main__':main()
