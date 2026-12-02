"""Version-pinned public finance resources on the capacity disk; resume by range."""
import concurrent.futures
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_url

ROOT=Path(__file__).resolve().parents[1]
DEST=Path('data/resources/huggingface')
CHUNK=32*1024*1024


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--destination',type=Path,default=DEST)
    parser.add_argument('--datasets-only',action='store_true')
    parser.add_argument('--manifest-output',type=Path,default=ROOT/'reports/finance_resource_downloads.json')
    args=parser.parse_args()
    sources=json.loads((ROOT/'reports/external_finance_sources.json').read_text())
    if args.datasets_only:sources=[s for s in sources if s['type']=='dataset']
    tasks=[];files=[]
    for source in sources:
        directory=args.destination/(source['type']+'--'+source['repo'].replace('/','--'));directory.mkdir(parents=True,exist_ok=True)
        for record in source['files']:
            if record['file'].endswith('.bin') or record['file']=='trainer_state.json':continue
            path=directory/record['file'];path.parent.mkdir(parents=True,exist_ok=True)
            url=hf_hub_url(source['repo'],record['file'],repo_type=source['type'],revision=source['revision'])+'?download=true'
            files.append((source,record,path))
            if path.exists() and path.stat().st_size==record['bytes'] and (not record['sha256'] or digest(path)==record['sha256']):continue
            for start in range(0,record['bytes'],CHUNK):
                end=min(start+CHUNK,record['bytes']);part=path.parent/'.parts'/path.name/str(start);part.parent.mkdir(parents=True,exist_ok=True)
                if part.exists() and part.stat().st_size==end-start:continue
                tasks.append((url,start,end,part,record['bytes']))
    def fetch(task):
        url,start,end,path,total=task
        for attempt in range(5):
            try:
                request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end-1}'})
                with urllib.request.urlopen(request,timeout=60) as response:
                    if not (response.status==200 and start==0 and end==total):
                        if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end-1}/{total}':
                            raise ValueError('Unexpected HTTP range response')
                    temporary=path.with_suffix('.partial')
                    with temporary.open('wb') as out:
                        while b:=response.read(1024*1024):out.write(b)
                if temporary.stat().st_size!=end-start:raise ValueError('Incomplete chunk')
                temporary.replace(path);return
            except Exception:
                if attempt==4:raise
                time.sleep(2**attempt)
    print('Download chunks:',len(tasks),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for i,_ in enumerate(pool.map(fetch,tasks),1):
            if i%16==0 or i==len(tasks):print(f'Chunks complete {i}/{len(tasks)}',flush=True)
    manifests={}
    for source,record,path in files:
        if not path.exists() or path.stat().st_size!=record['bytes']:
            temporary=path.with_suffix(path.suffix+'.assembling')
            with temporary.open('wb') as out:
                for start in range(0,record['bytes'],CHUNK):
                    with (path.parent/'.parts'/path.name/str(start)).open('rb') as f:
                        for b in iter(lambda:f.read(8*1024*1024),b''):out.write(b)
            temporary.replace(path)
        checksum=digest(path)
        if record['sha256'] and checksum!=record['sha256']:raise ValueError('Upstream SHA mismatch: '+str(path))
        manifests.setdefault(source['repo'],{'type':source['type'],'revision':source['revision'],'files':[]})['files'].append(
            {'file':str(path),'bytes':path.stat().st_size,'sha256':checksum,'upstream_lfs_verified':bool(record['sha256'])})
        print('Verified '+str(path),flush=True)
    result={'root':str(args.destination),'repositories':manifests}
    args.manifest_output.write_text(json.dumps(result,indent=2))
    import shutil
    for parts in args.destination.glob('*/.parts'):shutil.rmtree(parts)
    print('All public finance resources downloaded and verified',flush=True)


if __name__=='__main__':main()
