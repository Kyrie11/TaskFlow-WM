# Multi-GPU independent experiment launcher

Replace both `scripts/run_stage.py` and `scripts/run_womd_pilot.sh` together. The optional test is `tests/test_parallel_launcher.py`. No model, loss, dataset, or checkpoint format changes.

```bash
python -m unittest discover -s tests -p test_parallel_launcher.py -v
nvidia-smi
nohup python -u scripts/run_stage.py \
    --stage binding --data data/womd_v11_matched \
    --base runs/v2b_binding_parallel --batch 8 --workers 2 \
    --gpus 0 1 --jobs-per-gpu 4 \
    > v2b_binding_parallel.log 2>&1 &
echo $!
```

`--gpus 0 1` enables parallel scheduling; without it the old serial execution remains. The first four jobs run on GPU 0, the next three on GPU 1. Each worker sees only its assigned GPU (`cuda:0` within that process). IDs are CUDA device IDs/UUIDs, not remapped indices within an existing mask. If `CUDA_VISIBLE_DEVICES` is already set, the requested IDs must be a subset of that mask. When no mask/order is set, the launcher uses PCI bus order. The limit is concurrent model pipelines per GPU (train, factual evaluation, reactive evaluation), not GPU memory usage. More jobs/seeds are queued and slots reused. Each child uses the same Python interpreter as the launcher. OMP/MKL threads default to 1 in parallel mode unless already set.

Shared audit and toy data are prepared once, then workers execute independently; paired comparisons run once after all workers succeed and required files exist. Failed workers are recorded, other jobs continue, and the stage is marked failed if any worker fails. `SIGTERM` to the launcher requests cleanup of its process groups; `SIGKILL` cannot be handled. Do not run two launchers on the same GPU unless you have checked total capacity: the cap is per launcher, not system-wide.

```bash
tail -f v2b_binding_parallel.log
python -m json.tool runs/v2b_binding_parallel/parallel_status.json
tail -f runs/v2b_binding_parallel/seed_17/v2a_persistent/worker.log
watch -n 2 nvidia-smi
```

Outputs retain the existing `seed_17/<mode>/train/best.pt`, `test_id`, `test_ood`, `reactive_toy`, and `paired` structure. Each worker adds `worker.log`; the launcher writes `parallel_status.json` and `launch_status.json`. `collect_results.py` is unchanged. Use a fresh base directory for this version because the launcher code hash changes. Exact `--reuse-complete` only accepts matching config and fully trained existing checkpoints; partial checkpoint resume is not implemented. Do not delete or overwrite old results to start a new run.

Four models per GPU may exceed memory. Monitor first; if necessary use `--jobs-per-gpu 2` with a fresh base, keeping the batch size unchanged for controlled comparisons. `--workers 2` is a suggested I/O setting; the old default is 4 per job. There is no real CUDA/WOMD validation in the local CPU-only environment.
