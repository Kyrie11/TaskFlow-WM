"""Fail-closed stage launcher, optionally scheduling independent jobs across GPUs."""
import argparse
from collections import deque
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / 'scripts/run_womd_pilot.sh'
PRESETS = {
    'lag': ('v14_context v14_front_linear v14_front_lag3 v14_front_avg v14_front_mix','measurement'),
    'components': ('v11_resource v14_va v14_k v13_velocity_init v14_slow_mask v14_smooth','measurement'),
    'recipient': ('v13_velocity_init v14_broadcast v14_local v14_front v14_permuted','measurement'),
    'structure': ('v13_velocity_init v2d_nominal v2d_geometry v2d_refresh v2d_speed v2d_persistent','measurement'),
    'surface': ('v14_surface_off v14_shared v14_context v14_linear v14_quadratic v14_front_linear','measurement'),
    'control': ('v11_resource v13_velocity_init','measurement'),
    'mechanism': ('v11_resource v11_exposure v13_ego_only v13_no_self v13_mask v13_generic v13_typed', 'robust'),
    'free_binding': ('v11_resource v2b_feature_refresh v2b_feature_persistent v2c_feature_bind_only v2c_feature_anchor_only', 'robust'),
    'residual': ('v13_no_self v13_residual', 'robust'),
    'objective': ('global relative resource exposure', 'robust'),
    'v11': ('v11_global v11_relative v11_map_raw v11_resource v11_raw v11_exposure v11_hybrid', 'robust'),
    'exposure': ('v11_resource v11_raw v11_exposure v11_hybrid v12_exposure_pair v12_exposure_temporal v12_hybrid_temporal', 'robust'),
    'binding': ('v11_resource v2a_refresh v2a_persistent v2b_feature_refresh v2b_feature_persistent v2b_bind_only v2b_anchor_only', 'robust'),
}


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def stop_groups(processes):
    """Terminate whole worker groups, including shell and DataLoader children."""
    for proc in processes:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 5
    for proc in processes:
        try:
            proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    for proc in processes:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def run_phase(env, phase):
    proc = subprocess.Popen(['bash', str(PILOT)], env=dict(env, RUN_PHASE=phase),
                            start_new_session=True)
    try:
        rc = proc.wait()
        if rc:
            raise subprocess.CalledProcessError(rc, ['bash', str(PILOT), phase])
    except BaseException:
        stop_groups([proc])
        raise


def gpu_env(env, gpu):
    # One visible physical GPU per child; torch's 'cuda' is local cuda:0.
    return dict(env, CUDA_VISIBLE_DEVICES=gpu, DEVICE='cuda')


def run_parallel(env, base, seeds, modes, gpus, limit):
    jobs = [dict(seed=seed, mode=mode, status='queued')
            for seed in seeds for mode in modes]
    pending = deque(jobs)
    active = {}  # Popen -> (job, gpu)
    counts = dict.fromkeys(gpus, 0)
    report = base / 'parallel_status.json'

    def save():
        write_json(report, {'gpus': gpus, 'jobs_per_gpu': limit, 'jobs': jobs})

    save()
    try:
        while pending or active:
            for _ in range(limit*len(gpus)):
                if not pending or min(counts.values())>=limit:break
                gpu=(min(gpus,key=lambda dev:counts[dev]) if env.get('TFWM_BALANCE')=='1'
                     else next(dev for dev in gpus if counts[dev]<limit))
                if counts[gpu] < limit:
                    job = pending.popleft()
                    dst = base / f"seed_{job['seed']}" / job['mode']
                    dst.mkdir(parents=True, exist_ok=True)
                    log = dst / 'worker.log'
                    job.update(gpu=gpu, log=str(log.relative_to(base)))
                    child = dict(gpu_env(env, gpu), RUN_PHASE='models',
                                 SEEDS=str(job['seed']), MODES=job['mode'])
                    try:
                        with log.open('a', buffering=1) as f:
                            f.write(f"\n=== Launch seed={job['seed']} mode={job['mode']} GPU={gpu} ===\n")
                            proc = subprocess.Popen(['bash', str(PILOT)], env=child,
                                                    stdout=f, stderr=subprocess.STDOUT,
                                                    start_new_session=True)
                    except OSError as exc:
                        job.update(status='failed', error=str(exc))
                        save()
                        continue
                    active[proc] = (job, gpu)
                    counts[gpu] += 1
                    job.update(status='running', pid=proc.pid,start_s=time.time())
                    print(f"[START] GPU {gpu} ({counts[gpu]}/{limit}) seed={job['seed']} "
                          f"{job['mode']} pid={proc.pid} log={log}", flush=True)
                    save()
            for proc, (job, gpu) in list(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                del active[proc]
                counts[gpu] -= 1
                job.update(status='complete' if rc == 0 else 'failed', returncode=rc,elapsed_s=time.time()-job['start_s'])
                if rc:
                    stop_groups([proc])
                print(f"[{'DONE' if rc == 0 else 'FAILED'}] GPU {gpu} seed={job['seed']} "
                      f"{job['mode']} rc={rc}", flush=True)
                save()
            if active:
                time.sleep(0.5)
    except BaseException:
        stop_groups(list(active))
        for job, _ in active.values():
            job['status'] = 'cancelled'
        for job in pending:
            job['status'] = 'cancelled'
        save()
        raise
    failed = [f"seed_{j['seed']}/{j['mode']} ({j.get('log', '')})"
              for j in jobs if j['status'] != 'complete']
    if failed:
        raise RuntimeError('Worker failures; see worker.log: ' + ', '.join(failed))


def expected_outputs(base, seeds, modes, splits):
    expected = []
    for seed in seeds:
        for mode in modes:
            d = base / f'seed_{seed}' / mode
            expected.extend([d/'train/best.pt', d/'train/latest.pt', d/'train/history.jsonl',
                             d/'reactive_toy/metrics.json', d/'reactive_toy/scenes.csv'])
            for s in ('test_id', 'test_ood'):
                if splits.get(s):
                    expected.extend([d/s/'metrics.json', d/s/'scenes.csv'])
    missing = [str(x) for x in expected if not x.is_file()]
    if missing:
        raise RuntimeError(f'Missing outputs: {missing}')
    return expected


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=PRESETS, required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--base', required=True)
    p.add_argument('--modes')
    p.add_argument('--objective', choices=['legacy', 'robust', 'measurement'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--seeds', default='17')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--horizon', type=int, default=10)
    p.add_argument('--eval-horizon', type=int, default=20)
    p.add_argument('--samples', type=int, default=4)
    p.add_argument('--toy-scenes', type=int, default=64)
    p.add_argument('--max-scenes', type=int, default=0)
    p.add_argument('--eval-batch',type=int,default=0)
    p.add_argument('--scene-batch',type=int,default=0)
    p.add_argument('--batch-samples',action='store_true')
    p.add_argument('--eval-seed',type=int,help='Fix shared evaluation noise across training seeds')
    p.add_argument('--matched',action='store_true',help='Also run realized endpoint shape control')
    p.add_argument('--reuse-complete', action='store_true')
    p.add_argument('--gpus', nargs='+', help='Enable parallel jobs on these CUDA_VISIBLE_DEVICES IDs, e.g. 0 1')
    p.add_argument('--jobs-per-gpu', type=int, default=4, help='Maximum concurrent model pipelines per GPU (default: 4)')
    a = p.parse_args()
    if min(a.batch,a.epochs,a.horizon,a.eval_horizon,a.toy_scenes)<1 or min(a.eval_batch,a.scene_batch)<0:p.error('Invalid batch, horizon or epochs')
    if a.matched and a.eval_horizon!=20:p.error('Matched profiles require 20 ticks')
    if a.samples < 2:
        p.error('--samples must be at least 2 for factual evaluation')
    if a.jobs_per_gpu < 1:
        p.error('--jobs-per-gpu must be positive')
    if a.gpus:
        if a.device != 'cuda':
            p.error('--gpus requires --device cuda (default)')
        if len(set(a.gpus)) != len(a.gpus) or any(not re.fullmatch(r'(0|[1-9][0-9]*|(?:GPU|MIG)-[A-Za-z0-9/-]+)', g) for g in a.gpus):
            p.error('--gpus requires distinct CUDA device IDs or GPU/MIG UUIDs')
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible is not None and not set(a.gpus).issubset({g.strip() for g in visible.split(',')}):
            p.error('--gpus must be a subset of the existing CUDA_VISIBLE_DEVICES mask; use its actual IDs, not remapped indices')
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from taskflow.modes import MODES
    data = Path(a.data).resolve()
    base = Path(a.base).resolve()
    manifest = data/'manifest.json'
    if not manifest.is_file():
        p.error(f'Missing {manifest}')
    modes = (a.modes or PRESETS[a.stage][0]).split()
    seeds = [int(s) for s in a.seeds.split()]
    obj = a.objective or PRESETS[a.stage][1]
    if not modes or not seeds or set(modes)-set(MODES) or len(set(modes)) != len(modes) or len(set(seeds)) != len(seeds):
        p.error('Invalid modes/seeds')
    if any(m=='v13_velocity_init' or m.startswith(('v14_','v2d_')) for m in modes) and obj!='measurement':p.error('Use --objective measurement for velocity initialization comparisons')
    if 'v13_residual' in modes and obj=='legacy':p.error('Use robust or measurement for residual')
    if base == data or data in base.parents or base in data.parents:
        p.error('Data and run directories must be separate')
    base.mkdir(parents=True, exist_ok=True)
    with (base/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = dict(stage=a.stage, data=str(data), base=str(base), modes=modes, seeds=seeds,
                   objective=obj, device=a.device, epochs=a.epochs, batch=a.batch, workers=a.workers,
                   horizon=a.horizon, eval_horizon=a.eval_horizon, samples=a.samples,
                   toy_scenes=a.toy_scenes, max_scenes=a.max_scenes, gpus=a.gpus,
                   jobs_per_gpu=a.jobs_per_gpu if a.gpus else None,
                   manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   code_sha256=hashlib.sha256(b''.join(f.read_bytes() for f in sorted([*(ROOT/'taskflow').glob('*.py'), PILOT, Path(__file__).resolve()]))).hexdigest())
        cfg.update(matched=a.matched,eval_seed=a.eval_seed,eval_batch=a.eval_batch or a.batch,
                   scene_batch=a.scene_batch,batch_samples=a.batch_samples,mmap_shards=os.environ.get('TFWM_MMAP_SHARDS','32'))
        plan = base/'launch_config.json'
        if plan.exists():
            if not a.reuse_complete or json.loads(plan.read_text()) != cfg:
                p.error('Existing run: use fresh --base or exact --reuse-complete')
        elif any(base.glob('seed_*')):
            p.error('Untracked existing checkpoints: use fresh --base')
        write_json(plan, cfg)
        print(json.dumps(cfg, indent=2), flush=True)
        env = os.environ.copy()
        env.update(DATA=str(data), BASE=str(base), MODES=' '.join(modes), SEEDS=' '.join(map(str, seeds)),
                   OBJECTIVE=obj, DEVICE=a.device, EPOCHS=str(a.epochs), BATCH=str(a.batch),
                   WORKERS=str(a.workers), HORIZON=str(a.horizon), EVAL_HORIZON=str(a.eval_horizon),
                   SAMPLES=str(a.samples), TOY_SCENES=str(a.toy_scenes), MAX_SCENES=str(a.max_scenes),
                   RUN_OBS='0', RUN_MATCHED='1' if a.matched else '0', RANDOM_ANCHOR='0', STRICT_RUN='1', PYTHON_BIN=sys.executable)
        env.update(EVAL_BATCH=str(a.eval_batch or a.batch),SCENE_BATCH=str(a.scene_batch),BATCH_SAMPLES=str(int(a.batch_samples)))
        env['TFWM_BALANCE']='1' if a.stage in ('components','recipient','structure','surface','lag') else '0'
        env['TFWM_V14_AUDIT']='1' if a.stage in ('recipient','surface') else '0'
        env['EVAL_SEED']='' if a.eval_seed is None else str(a.eval_seed)
        status = base/'launch_status.json'
        write_json(status, {'status': 'running'})
        def interrupted(signum, frame):
            raise SystemExit(128 + signum)
        old_handler = signal.signal(signal.SIGTERM, interrupted)
        try:
            splits = json.loads(manifest.read_text())['splits']
            if a.gpus:
                if 'CUDA_VISIBLE_DEVICES' not in env:
                    env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
                env.setdefault('OMP_NUM_THREADS', '1')
                env.setdefault('MKL_NUM_THREADS', '1')
                print('[PREPARE] Shared audit and toy data', flush=True)
                run_phase(gpu_env(env, a.gpus[0]), 'prepare')
                print('[PARALLEL] Independent train/evaluation pipelines', flush=True)
                run_parallel(env, base, seeds, modes, a.gpus, a.jobs_per_gpu)
                expected_outputs(base, seeds, modes, splits)
                print('[COMPARE] All workers finished; paired comparisons', flush=True)
                run_phase(gpu_env(env, a.gpus[0]), 'compare')
            else:
                run_phase(env, 'all')
            expected = expected_outputs(base, seeds, modes, splits)
            if a.matched:
                extra=[base/f'seed_{seed}'/mo/'matched'/'shape_contrast'/f for seed in seeds for mo in modes for f in ('metrics.json','scenes.csv')]
                if not all(p.is_file() for p in extra):raise RuntimeError('Missing matched outputs')
                expected.extend(extra)
        except BaseException as e:
            write_json(status, {'status': 'failed', 'error': str(e) or type(e).__name__})
            raise
        finally:
            signal.signal(signal.SIGTERM, old_handler)
        write_json(status, {'status': 'complete', 'expected_files': len(expected)})
        print(f'Completed: {base}', flush=True)


if __name__ == '__main__':
    main()
