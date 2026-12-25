"""Run with all writers stopped. Default is inspection only. Retains originals and refuses conflicting files."""
import argparse, os, shutil, subprocess, time
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--old',type=Path,default=Path('/home/senzeyu2/code/TaskFlow-WM'))
p.add_argument('--new',type=Path,default=Path('/data0/senzeyu2/TaskFlow-WM'))
p.add_argument('--apply',action='store_true')
a=p.parse_args()
for k in ('runs','data'):
    src=a.old/k; dest=a.new/k
    print(src,'->',dest,flush=True)
    if src.is_symlink():
        if src.resolve()!=dest.resolve() or not dest.is_dir():raise ValueError(f'Check existing link {src}')
        continue
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):raise ValueError(dest)
    if not src.is_dir() and not dest.is_dir():raise FileNotFoundError(f'Neither directory exists for {k}')
    if dest.resolve()==src.resolve() or dest.resolve().is_relative_to(src.resolve()) or src.resolve().is_relative_to(dest.resolve()):raise ValueError('nested paths')
    if not a.apply:print('source',src.is_dir(),'destination',dest.is_dir());continue
    if src.is_dir():
        if shutil.which('rsync') is None:
            import hashlib
            def digest(p):
                h=hashlib.sha256()
                with p.open('rb') as f:
                    for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
                return h.digest()
            def copy_tree(s,d):
                if d.is_symlink():raise ValueError(d)
                d.mkdir(exist_ok=True,parents=True)
                for item in s.iterdir():
                    dst=d/item.name
                    if item.is_symlink():
                        if not os.path.lexists(dst):dst.symlink_to(os.readlink(item))
                        if not dst.is_symlink() or os.readlink(dst)!=os.readlink(item):raise ValueError(dst)
                    elif item.is_dir():copy_tree(item,dst)
                    elif item.is_file():
                        if dst.is_symlink():raise ValueError(dst)
                        if not dst.exists():
                            with item.open('rb') as f, dst.open('xb') as g:shutil.copyfileobj(f,g)
                            shutil.copystat(item,dst)
                        if digest(dst)!=digest(item):raise ValueError('Mutually inconsistent: '+str(dst))
                    else:raise ValueError('Unexpected file type '+str(item))
            copy_tree(src,dest)
        else:
            dest.mkdir(exist_ok=True,parents=True)
            cmd=['rsync','-aH','--no-owner','--no-group','--ignore-existing',str(src)+'/',str(dest)+'/']
            subprocess.run(cmd,check=True)
            diff=subprocess.run(['rsync','-rclni',str(src)+'/',str(dest)+'/'],check=True,capture_output=True,text=True)
            if diff.stdout.strip():raise RuntimeError('Conflicting files, BOTH trees kept: '+diff.stdout[:800])
    if not dest.is_dir():raise FileNotFoundError(dest)
    if src.exists():
        backup=src.with_name(f'{k}.before16.{time.time_ns()}')
        src.rename(backup);print('local backup retained:',backup)
    src.symlink_to(dest.resolve(),target_is_directory=True)
    if not src.samefile(dest):raise RuntimeError(src)
