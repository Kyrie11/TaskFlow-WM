"""Collect metrics and logs only (no checkpoints or raw/prepared data)."""
import argparse,zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True)
a=p.parse_args();root=Path(a.run);out=Path(a.out)
if not root.is_dir():raise FileNotFoundError(root)
out.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(root.rglob('*')):
        if f.is_file() and f.suffix in ('.json','.jsonl','.csv','.txt','.log') and 'toy' not in f.relative_to(root).parts:
            z.write(f,f.relative_to(root))
print(out)
