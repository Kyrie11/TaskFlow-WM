# TaskFlow-WM v17 服务器操作单

复用原服务器数据与索引。只将代码放入独立目录。结果默认在 /data0/senzeyu2/TaskFlow-WM/runs/round17，旧数据、原始记录和旧结果不改。全部操作在原 taskflow-wm 环境进行。无需 labels.ndjson，无需逐帧人工确认。

## 1　串行准备

将 TaskFlow-WM-v17.zip 放到 /home/senzeyu2/code。第一次解压，重入时从进入 v17 目录开始。

```bash
cd /home/senzeyu2/code
unzip TaskFlow-WM-v17.zip
cd /home/senzeyu2/code/TaskFlow-WM-v17
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export WOMD_ROOT=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
export R="$TF_HOME/runs/round17"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset TF_REINDEX
mkdir -p "$R"
python -c 'import numpy,pandas,torch,matplotlib; from waymo_open_dataset.protos import scenario_pb2; print(torch.__version__, torch.cuda.device_count()); assert torch.cuda.device_count()>=2'
nvidia-smi
df -h /data0 /dev/shm
ulimit -n
python research/round7/selftest.py
python scripts/flow17.py doctor
python scripts/flow17.py plan change axis pointer --name screen --horizon 20
```

自测会先打印一次 No completed jobs 来验证缺项汇总，末行应为 checks passed。环境若只缺 matplotlib，用原环境的包管理器安装 matplotlib。doctor 中 matched 和 wide 应为 validated。核对 matched 的 womd_v11_matched 与 index15，wide 的 womd15_wide 与 index15w。若原始 training 路径不同，改 WOMD_ROOT。若上轮确实用的是 index16 和 index16w，检查 cohort 与数据一致后改用 export TF_REINDEX=1，输出会带 _reindex。不要改旧 manifest 或把不同索引的结果混合。

## 2　一键路线，和第 3 节选一种

```bash
JOBS_PER_GPU=2 RECORDS=2000 nohup bash scripts/start17.sh > "$R/start.log" 2>&1 &
echo $! > "$R/start.pid"
tail -f "$R/start.log"
```

Ctrl+C 只结束 tail。先独占 GPU 0 跑宽图小批量 bench。通过后 CPU 几何、CPU 潜变量诊断、双 GPU 的 15 个训练任务并行，训练前自动运行真实批次梯度、未来信息隔离、首拍时钟及重放检查。全部结束后自动打包。首轮只跑 seed 17 的 val，未自动启动多种子或任何宽图重训。若只有 matched 数据，设置 BENCH_PROFILE=matched，bench 没有真实正门时不能声称验证了打开的冲突分支。若刚刚已独立通过 bench，可用 BENCH=0 跳过重复测量。等价检查失败时查看 bench.log，先调查失败，不能把失败当通过。

## 3　分步路线

同一终端沿用第 1 节的变量。小批量新旧对照先串行运行，避免其他 GPU 作业污染计时。bench.json 中 ratio 为旧耗时除以新耗时，大于 1 表示这批计算变快。核对 gate 和 nonzero 及所有分支的 grad_max、x_max。

```bash
set -o pipefail
python scripts/flow17.py bench --profile wide --gpus 0 2>&1 | tee "$R/bench.log"
```

通过后，下列三组可以并行。一个队列统一管理两卡，避免重复占用。脚本对已完成且配置一致的模型跳过，对中断的单个训练归档后重跑。CPU 诊断重复执行会刷新同名结果。

```bash
python scripts/flow17.py graph --records 2000 > "$R/graph.log" 2>&1 &
GEO_PID=$!
python scripts/flow17.py latent > "$R/latent.log" 2>&1 &
LAT_PID=$!
python scripts/flow17.py run change axis pointer --name screen --horizon 20 --seeds 17 --gpus 0 1 --jobs 2 --workers 1 --eval-batch 16
wait "$GEO_PID"
wait "$LAT_PID"
```

| 输出位置，相对 round17 | 重点 |
|---|---|
| graph2000/geometry.json、audit.csv、geometry.png | 范围、同层、近同时、排序、裁剪与误差原因，自动生成 |
| matched/latent.json | 历史与噪声四格、身份重置、跨身份延续、慢状态、错时重置 |
| wide/bench.json | 真实小批量旧版和新版前后向时间、最大误差、激活数 |
| matched/jobs/screen/status.json | planned 15，complete 15，partial false 为完整 |
| 同目录下 summary.csv、paired.csv、cluster.csv.gz | 各臂、配对差与选定场景的匿名差值。@ 表示同权重切换 |
| 同目录下每个任务的 train.jsonl、done.json、*.timing.json | 取批、验证、峰值、评分和整项耗时 |

change 含 pin、refresh、hold、post、near、mark 六项。axis 含 Off、双轴即时、纵向即时、双轴记忆、纵向记忆和延一拍纵向记忆六项。pointer 含 History 的 Off、Task、Tasklong 三项。所有训练 12 轮，前 2 轮单步，后 10 轮 20 步，训练 batch 32，采样 8，平滑 .02。clock 和 teacher 是 mark 的特权重放，不能算独立种子或上线模型。主比较固定在同一队列中，勿与 v16 的十步训练合并。

## 4　重试、并发和扩展

若没有完成项，report 会写缺项状态。先看各任务日志尾部和 status，再用相同 run 命令补跑。允许只改 --jobs 或 --gpus，修改采样数、种子、worker、batch 或 horizon 要换 --name。代码变更也需要新名称。可用下列命令观察运行情况。

```bash
nvidia-smi
tail -n 12 "$R"/matched/jobs/screen/*.log
cat "$R"/matched/jobs/screen/status.json
```

每卡 2 个为起点。有空闲算力、CPU 和内存带宽时可改 3，比较每小时完成数。峰值不含所有 CUDA 上下文。若显存紧张先降到每卡 1 个。若单作业采样溢出，改 --eval-batch 8 并改 --name screen_b8。若遇到打开文件上限，设 export TFWM_MMAP_SHARDS=24。没有训练任务必须重跑整个 wide 数据集。

若近同时组不足，可独立扩样，原 2,000 条包含在内。以下为可选项。

```bash
python scripts/flow17.py graph --records 10000 > "$R/graph10000.log" 2>&1
```

仅当验证集通过研究报告第 8 节的判断，再另建 9 臂 × 3 种子复现队列。与 screen 串行。原 test_id、test_ood 已被看过，不能替代新的盲测集。

```bash
python scripts/flow17.py run confirm --name confirm17 --horizon 20 --splits test_id,test_ood --seeds 17 29 43 --gpus 0 1 --jobs 2 --workers 1 --eval-batch 16
```

## 5　最后打包，仅在所有写入停止后执行

若任务中断也能打包，内部会重建缺项清单。需要从头重算统计可先单独执行 python scripts/flow17.py report。归档不含原始轨迹、模型权重、训练分片或全量候选，只包含汇总、选定匿名场景差、诊断、图、配置与日志尾部。请上传 /data0/senzeyu2/TaskFlow-WM/runs/TaskFlow-WM-R17-upload.zip。

```bash
python scripts/flow17.py pack
```
