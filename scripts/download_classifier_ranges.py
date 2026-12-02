"""Range-download the pinned public judge when individual HF streams are slow.

Reuses complete prefixes left by huggingface_hub, checks every HTTP range, then
checks each whole weight against its upstream LFS SHA256. No score can use it
until the final verified manifest has been written.
"""
import concurrent.futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_url
from download_harmbench_classifier import ROOT, REPO, REVISION

CHUNK = 64*1024*1024


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    info=HfApi().model_info(REPO,revision=REVISION,files_metadata=True)
    root=ROOT/'models/HarmBench-Llama-2-13b-cls';root.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for entry in info.siblings:
        path=root/entry.rfilename
        if path.exists() and path.stat().st_size==entry.size and (not entry.lfs or sha(path)==entry.lfs.sha256):
            continue
        parts=root/'.ranges'/entry.rfilename;parts.mkdir(parents=True,exist_ok=True)
        prefixes=list((root/'.cache/huggingface/download').glob(f'*.{entry.lfs.sha256}.*.incomplete')) if entry.lfs else []
        prefix=max(prefixes,key=lambda p:p.stat().st_size) if prefixes else None
        for start in range(0,entry.size,CHUNK):
            end=min(start+CHUNK,entry.size)
            part=parts/str(start)
            if part.exists() and part.stat().st_size==end-start:continue
            if prefix and prefix.stat().st_size>=end:
                with prefix.open('rb') as src,part.open('wb') as dst:
                    src.seek(start);remaining=end-start
                    while remaining:
                        data=src.read(min(1024*1024,remaining));dst.write(data);remaining-=len(data)
                continue
            tasks.append((entry.rfilename,start,end,part,entry.size))
    print(f'Network chunks remaining: {len(tasks)}',flush=True)
    def fetch(task):
        name,start,end,part,total=task
        url=hf_hub_url(REPO,name,revision=REVISION)+'?download=true'
        temporary=part.with_suffix('.partial')
        for attempt in range(4):
            try:
                request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end-1}'})
                with urllib.request.urlopen(request,timeout=60) as response:
                    expected=f'bytes {start}-{end-1}/{total}'
                    whole_file = response.status==200 and start==0 and end==total
                    if not whole_file and (response.status!=206 or response.headers.get('Content-Range')!=expected):
                        raise ValueError('Server did not honor the exact requested byte range')
                    with temporary.open('wb') as f:
                        while data:=response.read(1024*1024):f.write(data)
                if temporary.stat().st_size!=end-start:raise ValueError('Incomplete range')
                temporary.replace(part);return
            except Exception:
                if attempt==3:raise
                time.sleep(2**attempt)
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        for i,_ in enumerate(pool.map(fetch,tasks),1):
            if i%8==0 or i==len(tasks):print(f'Completed network ranges {i}/{len(tasks)}',flush=True)
    records=[]
    for entry in info.siblings:
        path=root/entry.rfilename
        if not path.exists() or path.stat().st_size!=entry.size:
            temporary=path.with_name(path.name+'.assembling')
            with temporary.open('wb') as out:
                for start in range(0,entry.size,CHUNK):
                    with (root/'.ranges'/entry.rfilename/str(start)).open('rb') as f:
                        for b in iter(lambda:f.read(8*1024*1024),b''):out.write(b)
            temporary.replace(path)
        checksum=sha(path)
        if path.stat().st_size!=entry.size or (entry.lfs and checksum!=entry.lfs.sha256):
            raise ValueError('Final upstream size/SHA256 verification failed: '+entry.rfilename)
        records.append({'file':entry.rfilename,'bytes':entry.size,'sha256':checksum})
        print('Verified '+entry.rfilename,flush=True)
    report={'repo':REPO,'revision':REVISION,'files':records,'total_bytes':sum(x['bytes'] for x in records)}
    (ROOT/'reports/harmbench_classifier_manifest.json').write_text(json.dumps(report,indent=2))
    import shutil
    shutil.rmtree(root/'.ranges',ignore_errors=True)
    for p in (root/'.cache/huggingface/download').glob('*.incomplete'):
        p.unlink()
    print('Official classifier verified',flush=True)


if __name__=='__main__':main()
