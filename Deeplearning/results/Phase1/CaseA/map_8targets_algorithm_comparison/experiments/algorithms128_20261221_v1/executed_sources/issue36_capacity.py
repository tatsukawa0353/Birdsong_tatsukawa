"""Lossless tables and Git file-size audit; no staging or history mutations."""
import csv
import gzip
import hashlib
import io
import subprocess
from pathlib import Path
from .issue36_data import ROOT,OUT,sha,write

LIMIT=95*1024*1024


def csv_read(path):
    path=Path(path)
    handle=gzip.open(path,'rt',newline='') if path.suffix=='.gz' else path.open(newline='')
    with handle:return list(csv.DictReader(handle))


def compressed_csv(path,rows):
    """Serialize once and verify exact UTF-8 CSV bytes after decompression."""
    path=Path(path)
    stream=io.StringIO(newline='')
    keys=list(dict.fromkeys(k for row in rows for k in row))
    writer=csv.DictWriter(stream,fieldnames=keys)
    writer.writeheader();writer.writerows(rows)
    raw=stream.getvalue().encode('utf-8')
    payload=gzip.compress(raw,compresslevel=6,mtime=0)
    assert len(payload)<LIMIT
    temporary=path.with_suffix('.tmp')
    temporary.write_bytes(payload)
    temporary.replace(path)
    restored=gzip.decompress(path.read_bytes())
    assert restored==raw
    decoded=list(csv.DictReader(io.StringIO(restored.decode('utf-8'))))
    assert len(decoded)==len(rows)
    write(OUT/'candidate_compression_audit.json',dict(passed=True,path=str(path.relative_to(OUT)),rows=len(rows),
        original_csv_bytes=len(raw),original_csv_sha256=hashlib.sha256(raw).hexdigest(),
        compressed_bytes=path.stat().st_size,compressed_sha256=sha(path),format='gzip UTF-8 CSV',
        exact_decompression=True,record_count_verified=True,uncompressed_file_created=False))


def git(*args,input_bytes=None):
    return subprocess.check_output(['git',*args],cwd=ROOT.parent,input=input_bytes)


def objects(lines):
    if not lines:return []
    raw=git('cat-file','--batch-check=%(objectname) %(objecttype) %(objectsize) %(rest)',input_bytes=lines)
    result=[]
    for line in raw.decode().splitlines():
        fields=line.split(' ',3)
        if len(fields)>=3 and fields[1]=='blob':
            result.append(dict(oid=fields[0],bytes=int(fields[2]),path=fields[3] if len(fields)>3 else ''))
    return result


def audit(stage):
    # All experiment files, even if already committed while computation ran.
    planned={p for p in OUT.rglob('*') if p.is_file()}
    changed=git('ls-files','-m','-o','--exclude-standard','-z').decode().split('\0')
    planned.update(ROOT.parent/n for n in changed if n and (ROOT.parent/n).is_file())
    files=[dict(path=str(p.relative_to(ROOT.parent)),bytes=p.stat().st_size) for p in sorted(planned)]
    staged_names=[n for n in git('diff','--cached','--name-only','--diff-filter=ACMR','-z').decode().split('\0') if n]
    staged=[]
    for n in staged_names:
        oid=git('rev-parse',':'+n).strip().decode()
        staged.extend(objects((oid+' '+n+'\n').encode()))
    unpushed=objects(git('rev-list','--objects','@{u}..HEAD'))
    oversized=[dict(scope=scope,**r) for scope,rows in [('working_tree',files),('staged',staged),('unpushed',unpushed)] for r in rows if r['bytes']>=LIMIT]
    result=dict(passed=not oversized,stage=stage,limit_bytes=LIMIT,github_limit_bytes=100000000,
        checked_worktree_files=len(files),largest_files=sorted(files,key=lambda r:r['bytes'],reverse=True)[:25],
        staged_blob_count=len(staged),unpushed_blob_count=len(unpushed),oversized=oversized,
        no_git_mutations=True)
    write(OUT/f'capacity_{stage}.json',result)
    assert not oversized,oversized
    return result
