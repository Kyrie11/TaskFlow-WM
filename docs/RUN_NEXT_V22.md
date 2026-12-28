# TaskFlow-WM V22 ｜ 双 A30 操作单

## 1　环境与依赖，先串行执行

沿用 V21 的 Conda 环境。把代码包放在 /home/senzeyu2/code。首次解压到新目录。旧 runs/round20、runs/round21 和数据只读，不改索引，不需要 labels.ndjson。旧训练目录的权重不能用上传的摘要包替代。

```bash
cd /home/senzeyu2/code
unzip -n TaskFlow-WM-v22.zip
cd /home/senzeyu2/code/TaskFlow-WM-v22
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export WOMD_ROOT=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
export R="$TF_HOME/runs/round22"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TF_REINDEX
mkdir -p "$R"
nvidia-smi
df -h /data0 /dev/shm
python -c 'import torch,numpy,pandas; print(torch.__version__,torch.cuda.device_count()); assert torch.cuda.is_available()'
python research/round12/selftest.py
python scripts/flow22.py doctor
python scripts/parents22.py
python scripts/flow22.py plan core event pulse --name main --seeds 17 29 43
```

检查 matched 显示 validated，计划显示 48 jobs。parents22.json 的 problems 记录旧训练文件缺失及影响分支。主队列依赖原有 matched 数据 data/womd_v11_matched、runs/index15、round21/matched/jobs/main 与 round21/replication/matched/jobs/rep 中的 best.pt。额外的 scale 检查读取 round20 原始主队列及复验队列中的最佳轮、必要时末轮。若只有 scale 缺文件可设 SCALE=0。几何分支另需原始 WOMD training TFRecord 和 Waymo protobuf。重新打开终端时重做 cd、export 和 unset。

可先跑 3 轮冒烟检查。该命令另用 smoke22 目录，不复用已完成权重。正式队列也会用真实训练批次运行前向、反传、未来信息隔离、事件概率和零修正一致性预检。

```bash
python scripts/flow22.py run smoke --name smoke22 --seeds 17 --gpus 0 1 --jobs 1
```

## 2　推荐一键版

```bash
GPU_IDS="0 1" JOBS_PER_GPU=2 RECORDS=4000 SCALE=1 nohup bash scripts/start22.sh > "$R/start.log" 2>&1 &
echo $! > "$R/start.pid"
tail -f "$R/start.log"
```

Ctrl+C 只退出日志跟踪。脚本在每个 GPU 阶段启动前按空闲显存排序，要求每卡至少 1024+4096×并发数 MiB。两张卡各两个任务为默认值。无合适卡则尝试每卡一个，双并发队列失败后会以每卡一个再试一次。不改变种子、批量和训练几何。阶段入口检查无法预留显存。若另一任务占满某卡，可指定 GPU_IDS="0" 或 "1"。

|阶段|执行关系|产物|
|---|---|---|
|父权重和数据索引检查|先执行|doctor.json、parents22.json|
|CPU 诊断|几何与另一支并行，后者先做支持再做噪声，均与 GPU 队列并行|geometry/physical22.csv、physical_pairs.csv、physical22.svg、support/support22.csv、state/noise22.csv|
|GPU 主队列|每张卡独立进程，多臂并行|matched/jobs/main 下的 status、paired、summary、guard、cluster 与逐臂结果|
|焦点车与事实风险|等待主队列完整。两卡可用时各占一张，只有一张时串行|focal/focal22.csv、residual22.csv、focal_scene22.csv.gz，主队列 risk22.csv 与逐种子 risk 目录|
|预测尺度|依赖历史权重，一键版放在上述步骤后，主队列异常也会尝试|scale/scale22.csv、scale_scene22.csv.gz|
|打包|等 CPU 和 GPU 子进程退出|runs/TaskFlow-WM-R22-upload.zip|

**48 项包含 17 项复用权重重新评估、25 项完整训练和 6 项冻结主干短训练。** 每个种子共 16 臂，主干与旧结果使用同一 12 轮基准、20 拍预测和 8 次采样。Level 和 Pulse 直接以旧 Refresh-Maint 为父模型，只拟合 3 个纵向系数，固定 3 轮。配置中 updates 是对应的完整基准预算，fit_updates 是本次实际优化步数。单项续跑按 done.json 跳过，未完成目录移至当前 profile 的 incomplete 后重跑。修改了源码或计划应换新目录名，避免混合不同实验。单独重跑诊断时会覆盖对应的派生表。

## 3　手动版和补跑

不要和一键版同时运行。手动版不会自动选卡或降并发。以下第一段的 CPU 任务和主队列可并行。

```bash
python -u -m tf22.geometry --root "$WOMD_ROOT" --out "$R/geometry" --records 4000 >"$R/geometry.log" 2>&1 &
G=$!
python -u -m tf22.support >"$R/support.log" 2>&1 &
S=$!
python scripts/flow22.py run core event pulse --name main --seeds 17 29 43 --gpus 0 1 --jobs 2
wait "$S"
python -u -m tf22.noise >"$R/noise.log" 2>&1
wait "$G"
```

确认主队列 status.json 的 complete 为 48 且 partial 为 false。以下焦点车只用第 0 卡，三次风险评估在第 1 卡串行。风险合并必须等三次完成。焦点车优先读取已有 round21/replication/focal20.csv，若缺失会用旧权重恢复。scale 可在任何空闲卡单独运行。

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m tf22.focal >"$R/focal.log" 2>&1 &
F=$!
for seed in 17 29 43; do
  CUDA_VISIBLE_DEVICES=1 python -u -m tf22.risk --queue "$R/matched/jobs/main" --seed "$seed"
done
python -m tf22.risk pool
wait "$F"
CUDA_VISIBLE_DEVICES=0 python -u -m tf22.scale
```

## 4　回传内容与判断顺序

1. 看主表中的 Base-Rest 对 Copy、Yaw、NoYaw、Core。检查 lateral_abs20 与 longitudinal_abs20。先分离重编码、角度、目标边界，再讨论持续任务。
2. 看 Dual-Maint 的同权重 @dual-openonly、@dual-newonly、@dual-rescue 与自身，以及独立训练 Dual-Rescue。主要读取 exit_open、exit_new、open10、new10、contest_early、moving_change。比较 pre_at_event、exec_at_event、fallback_fraction、post1_5_ade、post6_10_ade、time_joint19。@ 表示推理时替换。原版自动生成的比较有些方向相反，以 contrast 左减右为准。
3. 看 Pulse 对 Level、Refresh-Maint 和 @refresh-disabled 的同权重回放。确认 activation22 和 change22 实际非零，再判断边界后净收益。执行器辅助分支冻结，不把拟合收益等同于事件校准。
4. focal22.csv 的 legacy 用旧非空定义，open 和 new 用新首次退出定义。open10 和 new10 限前十拍。residual22.csv 给旧早期组校正后的配对剩余差。不要把焦点车的未来强制引用理解成上线输入。
5. scale 中 a 与 k 是加速度和曲率噪声倍率。risk 为事实近距代价。support 仅为单轴探索，未生成替代动作结果。geometry 新增 near_match，分母以 physical_pairs.csv 中对应的 scenes 为准。以上与训练结果一并回传。

若训练部分失败，可以先执行 python scripts/flow22.py report，再检查相应日志。支持不完整打包。自动脚本和手动训练全部退出后，独立打包命令如下。最终只需上传 /data0/senzeyu2/TaskFlow-WM/runs/TaskFlow-WM-R22-upload.zip，不包含原始轨迹或模型权重。

```bash
cd /home/senzeyu2/code/TaskFlow-WM-v22 && TF_HOME=/data0/senzeyu2/TaskFlow-WM python scripts/pack22.py
```
