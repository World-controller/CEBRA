"""Create an anonymous code archive from an explicit public-file inventory.

Never copies .git, environments, experiment outputs, raw datasets, old scorer
pickles, old paper images or the local implementation/review ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def public_files(root=ROOT):
    root=Path(root)
    files=[]
    for name in ['README.md','LICENSE','NOTICE','CONTRIBUTING.md','SECURITY.md','SUPPORT.md','.gitignore','pytest.ini']:
        files.append(root/name)
    for pattern in ['requirements*.txt','docs/*.md','configs/*.json','models/*.pt','models/*.pt.meta.json',
                    'models/README.md','src/**/*.py','tests/*.py','tools/*.py','examples/smoke/*.md',
                    'examples/smoke/*.json','examples/smoke/*.jsonl','assets/cebra-neural.svg',
                    'assets/framework.png','assets/framework.pdf']:
        files.extend(root.glob(pattern))
    files=sorted(set(files))
    if any(not p.is_file() or p.is_symlink() for p in files):
        raise ValueError('Public inventory must consist of regular files, not symlinks.')
    return files


def private_text_hits(name,data):
    # Construct generic patterns without baking any submitting author's identity
    # into a public privacy test. A private external denylist can be added at audit.
    patterns={
        'home path':rb'/(?:Users|home|root)/[A-Za-z0-9_.-]+/',
        'email':rb'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}',
        'credential':rb'(?:ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{24,})',
    }
    return [{'file':name,'kind':kind} for kind,pattern in patterns.items() if re.search(pattern,data)]


def scan_file(path,name):
    data=path.read_bytes()
    if path.suffix=='.pt':
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return [hit for member in z.namelist() if member.endswith('.pkl')
                    for hit in private_text_hits(name+':'+member,z.read(member))]
    return private_text_hits(name,data)


def export(output,root=ROOT):
    output,root=Path(output),Path(root)
    if output.exists():
        raise ValueError('Archive already exists; choose a new output path.')
    files=public_files(root)
    hits=[hit for path in files for hit in scan_file(path,path.relative_to(root).as_posix())]
    if hits:
        raise ValueError('Private text detected: '+json.dumps(hits))
    output.parent.mkdir(parents=True,exist_ok=True)
    # Reproducible, nameless timestamps and no filesystem owner metadata.
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for path in files:
            info=zipfile.ZipInfo('CEBRA/'+path.relative_to(root).as_posix(),date_time=(2026,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644<<16
            z.writestr(info,path.read_bytes())
    return {'files':len(files),'bytes':output.stat().st_size,
            'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'generic_private_text_hits':len(hits)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--output',type=Path,required=True)
    print(json.dumps(export(p.parse_args().output),indent=2))
