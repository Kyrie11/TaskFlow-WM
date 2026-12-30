#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_HOME="${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}"
python - <<'PY'
import os,json,time,subprocess,hashlib
from pathlib import Path
r=Path(os.environ['TF_HOME'])/'runs'
out=r/('R27_upload_'+str(time.time_ns()))
out.mkdir(parents=True)
partial=False
for tag,name in [('0','round27'),('1','round27_linked')]:
    root=r/name
    if tag=='1' and not root.exists():continue
    last=root/'latest.json'
    prev=last.read_bytes() if last.exists() else None
    rc=subprocess.run(['bash','scripts/start27.sh','pack'],env=dict(os.environ,TF_ROUTES=tag)).returncode
    if not last.exists() or last.read_bytes()==prev:
        raise SystemExit('No fresh bundle for '+name+'. Check job locks and pack log.')
    meta=json.loads(last.read_text())
    if rc and not meta['partial']:raise SystemExit('pack failed '+name)
    partial=partial or meta['partial']
    for item in meta['reports']+meta['details']:
        src=Path(meta['folder'])/item['name']
        if hashlib.sha256(src.read_bytes()).hexdigest()!=item['sha256']:raise ValueError(src)
        os.link(src,out/src.name)
print('Upload all ZIP files from',out,'partial=',partial)
if partial:raise SystemExit(1)
PY
