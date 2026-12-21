"""Collect metrics and logs only (no checkpoints or raw/prepared data)."""
import argparse,zipfile,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);p.add_argument('--require-complete',action='store_true')
a=p.parse_args();root=Path(a.run);out=Path(a.out)
if not root.is_dir():raise FileNotFoundError(root)
if a.require_complete and (not (root/'launch_status.json').is_file() or json.loads((root/'launch_status.json').read_text()).get('status')!='complete'):raise RuntimeError('Run is not marked complete; inspect logs or omit --require-complete for partial diagnostic export')
out.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(root.rglob('*')):
        if f.is_file() and f.suffix in ('.json','.jsonl','.csv','.txt','.log') and 'toy' not in f.relative_to(root).parts:
            z.write(f,f.relative_to(root))
print(out)
