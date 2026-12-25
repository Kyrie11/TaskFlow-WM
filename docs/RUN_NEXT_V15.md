# TaskFlow-WM V15 服务器操作单

本轮只读取真实 WOMD。优先做 Oracle 参考任务与身份诊断。所有入口从新工程根目录执行。旧权重、旧代码和原始数据保持原位。新训练不依赖旧权重。两卡示例按上轮服务器目录写，GPU 编号可改，程序不请求独占。新目录需能写入，沿用已有 Torch、NumPy、pandas 环境。原始地图额外需要 Scenario protobuf。

## 1　最短路径。先运行这一组即可

```bash
unzip TaskFlow-WM-v15.zip
cd TaskFlow-WM-v15
export DATA=/home/senzeyu2/code/TaskFlow-WM/data/womd_v11_matched
export ROOT=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
export INDEX=runs/index15 LATENT=runs/filter15 BASE=runs/v15_screen
export GPUS="0 1" JOBS_PER_GPU=2 BATCH=32 EVAL_BATCH=8 WORKERS=2 SEEDS=17
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/start15.sh
```

默认一个种子、9 个训练任务、只在 val 筛查。输出 `runs/v15_screen_summary.zip`。若服务器暂时只有处理好的 NPY 分片，用 `MAP=0 bash scripts/start15.sh`，原图检索后补。没有 shard 时仅凭上轮结果包无法训练。下面是上轮 manifest 对应的重建参数，已有 DATA 者跳过，原始文件顺序和版本需一致。

```bash
export DATA=data/rebuilt15
python -m taskflow.prepare --root "$ROOT" --out "$DATA" --map-policy agent \
 --agents 32 --lanes 512 --conflicts 64 --max-train-records 30000 \
 --max-validation-records 5000 --seed 17 --holdout-layout junction
```

一键脚本并行启动地图检索和数据索引。索引生成后，在本地真实训练样本上检查缓存开关、梯度和时间边界，再把 CPU 滤波、可观测曲面与 GPU 训练并行。首次按 cohort 文件检查实际样本量。默认按 2 个 GPU 各 2 个训练进程执行。V15 没有设备锁，旧 next14.sh 也默认改为共享。不要同时开一键入口与相同的分步入口。

## 2　适合分开调度的全部命令

以下与第 1 节复用同一套环境变量。每行带 & 的可以同时执行。运行前确认使用不同的空输出目录。分步执行时在第 2A 之后就能核查支持量，必要时先扩大真实 WOMD。

### 2A　地图和索引并行

```bash
mkdir -p runs
python scripts/probe_graph.py --root "$ROOT" --records 500 --seed 17 --out runs/graph15 --export >runs/graph15.log 2>&1 &
map_pid=$!
CUDA_VISIBLE_DEVICES=0 python -m taskflow.episodes15 --data "$DATA" --out "$INDEX" --device cuda --batch 16 --workers 2
python scripts/check15.py --data "$DATA" --index "$INDEX"
python -m json.tool "$INDEX/cohort.json"
```

重点看各 split 下 assigned、compete、shuffled_changed、ego_lead、group_replacement、group_reacquired、group5_replacement、ever_shared 和 ever_old 的 scenes、actors 及可赋任务数。这里按 t10 有效统计，评分进一步要求 t10–30 连续可见，最终分母以 summary.csv 为准。old_role 是旧门，shared_point 是当前车道对 approach。ever 在 20 个真实决策时刻做逻辑或。两者都不是独立标签。

### 2B　索引完成后的三个独立分支

```bash
python -m taskflow.filter15 --data "$DATA" --index "$INDEX" --out "$LATENT" >runs/filter15.log 2>&1 &
filter_pid=$!
python -m taskflow.observable15 --data "$DATA" --index "$INDEX" --out runs/obs15.json >runs/obs15.log 2>&1 &
obs_pid=$!
python scripts/next15.py oracle identity --replay --splits val &
fit_pid=$!
wait "$fit_pid" && wait "$filter_pid" && wait "$obs_pid" && wait "$map_pid"
python scripts/report15.py --base "$BASE"
```

`--replay` 对训练好的同一权重再做错指、匹配置换、冻结几何、刷新或关闭响应等适用操作，不增加拟合次数。每种配置保留本地最佳权重。日志在 BASE 下以模型和种子命名。若只有一个子进程失败，先查 .log，将该未完成子目录移到 BASE 外，再以完全相同的参数重启。已完成且版本和参数相同的任务会跳过。索引或滤波目录若残缺，请改用新目录。数据、代码、索引或筛查与正式比较变化时另起 BASE。

### 2C　扩展。按问题选择，无需全部重跑

每个阶段均可用同一命令追加。调度器将所列阶段的所有独立任务放入同一个并发队列，去掉重复的模型和种子。先运行计划命令，核对任务数。推荐在同一 BASE 延续相同参数与 --replay 开关，保留前面 9 个成果。

| 阶段 | 运行条件 | 具体比较 |
|---|---|---|
| oracle | 索引完成 | base、coverage、type、flat、oracle、wrong、shuffle |
| identity | 索引完成 | pin、refresh，按日志换绑分层 |
| surface | 索引完成 | off、角色 mask、广域差分 local、共享斜率、条件线性、二次、正负分段 |
| smooth | 索引完成 | off 和 linear 各自比较 λ=0、0.005、0.02 |
| factor | 索引完成，建议 Oracle 有信号后 | base、oracle、wrong 各自显式分支开关，追加按任务存在和按具体 Ego 引用门控 |
| online | 索引完成 | 历史指针的 off、linear、task。训练用参考标签辅助，预测只看历史 |
| latent | filter15 结束 | 两态过滤先验的 off、linear、task。先验仅在 t10 初始化 |

```bash
# 查看全部命令，不训练
python scripts/next15.py oracle identity surface smooth factor online latent --replay --splits val --plan
# 已完成第 1 节时，按需追加。若只想测曲面，去掉其余阶段名
python scripts/next15.py surface smooth factor online latent --replay --splits val
python scripts/report15.py --base "$BASE"
```

若按下列方式分到独立终端，所有行可并行，BASE 必须不同。每行均为独立队列，公共基线可能重复计算，不能把由此得到的相同种子当作新证据。总耗时优先选上面的合并队列。下面仅示范按资源切开，latent 需先有已完成的 filter15。

```bash
GPUS="0 1" JOBS_PER_GPU=2 BASE=runs/ab15 python scripts/next15.py oracle identity factor --replay --splits val &
GPUS="0 1" JOBS_PER_GPU=1 BASE=runs/cd15 python scripts/next15.py surface smooth --replay --splits val &
GPUS="0 1" JOBS_PER_GPU=1 BASE=runs/ef15 python scripts/next15.py online latent --replay --splits val &
wait
for b in runs/{ab,cd,ef}15; do python scripts/report15.py --base "$b"; done
```

### 2D　独立几何审核

地图导出完成后即可并行进行。抽样不看候选名单。独立审阅原始地图和截至 t10 的历史，只给审阅者 blind.ndjson。acceptable 由盲审的交点集合构成，每个三元组为小车道 ID、大车道 ID、沿小 ID 方向排序的交点序号（从 0 起）。空列表代表确认无交点，null 代表未知。先独立落点，再映射序号，不用命中清单反推答案。补上 stratum，保留阴性。

```bash
python scripts/graph_report.py --candidates runs/graph15/local_candidates.ndjson \
 --labels labels.ndjson --k 8 > runs/graph15/score.json
python scripts/report15.py --base "$BASE"
```

无独立标注时跳过 score。样本不足可先改 `--records 5000 --out runs/graph15b`，汇总指定 `--graph runs/graph15b`。相同 seed 的前 500 条会重复，不能把两批相加。跨层、连接段、交点排序、冲突区轮廓和进出时刻需各自审核。

## 3　确认与扩样

初筛只看 val。先选定方案与指标，再做三种子比较。当前 test_id / test_ood 已多轮查看，只用于研发复核。要做论文最终检验，应另按源日志预留未参与选择的片段，确保同一源的相邻窗口不跨集合。现有分片只记录 SID，不能据此证明源文件独立。

```bash
# 只确认 Oracle 与身份，默认评估 test_id、test_ood
SEEDS="17 29 43" BASE=runs/v15_confirm python scripts/next15.py oracle identity --replay
python scripts/report15.py --base runs/v15_confirm
# 若已决定全跑，可直接替代上一行训练命令，最多 30×3 个唯一训练
SEEDS="17 29 43" BASE=runs/v15_confirm python scripts/next15.py oracle identity surface smooth factor online latent --replay
python scripts/report15.py --base runs/v15_confirm
```

速度试验可用 `BATCH=64 EPOCHS=12 WARMUP=2`，但更新次数减半。等更新比较建议如下，另设 BASE。先看总完成任务/小时、val 曲线和显存峰值。若 GPU 利用率已满，继续加进程可能拖慢。I/O 等待在旧 bench 中很低。

```bash
BATCH=64 EPOCHS=24 WARMUP=4 SEEDS=17 BASE=runs/v15_b64 \
 python scripts/next15.py oracle --splits val --replay
python scripts/report15.py --base runs/v15_b64
```

真实换绑不足时，在原始 WOMD 中扩大取数。下面属于新的开发数据，和原 matched 有重叠，不能并入旧测试当独立样本。holdout-layout none 允许训练看到路口，用于机制发现，只有 test_id。原 junction 外推比较单独保留。

```bash
python -m taskflow.prepare --root "$ROOT" --out data/womd15_wide --map-policy agent \
 --agents 48 --lanes 768 --conflicts 96 --max-train-records 60000 \
 --max-validation-records 10000 --seed 17 --holdout-layout none
DATA=data/womd15_wide INDEX=runs/index15w LATENT=runs/filter15w OBS=runs/obs15w.json \
 BASE=runs/wide15 MAP=0 bash scripts/start15.sh
SEEDS="17 29 43" DATA=data/womd15_wide INDEX=runs/index15w LATENT=runs/filter15w \
 BASE=runs/wide15confirm python scripts/next15.py oracle identity --splits test_id --replay
python scripts/report15.py --base runs/wide15confirm --latent runs/filter15w --obs runs/obs15w.json
```

若有独立参考标注，按 review_local.csv 填 reviewed_ref，使用原 track ID、open 或 unknown。所有未审条目视为未知，不和几何代理混填。训练、验证和测试需各有足量审阅，优先在有多个参考候选的真实片段做双人盲审。

```bash
CUDA_VISIBLE_DEVICES=0 python -m taskflow.episodes15 --data "$DATA" --out runs/index15r \
 --labels reviewed.csv --device cuda
INDEX=runs/index15r BASE=runs/review15 python scripts/next15.py oracle identity --splits val --replay
python scripts/report15.py --base runs/review15
```

## 4　返回哪些文件

最小返回是 `runs/v15_screen_summary.zip`。其内有 cohort、分种子分组 summary.csv、差值 paired.csv、配置与训练记录。若存在同索引的 discovery.json、obs15.json 或地图 graph.json、score.json 也会一起归档。其他 BASE 各返回对应的 _summary.zip 即可。已去除原始轨迹、逐行 SID、标签、NPZ 和权重。配置可能含本机目录名。若几何验证后补，重新汇总一次。

paired.csv 的 contrast 两项代表前减后，四项代表第一对差减第二对差，@ 表示同权重回放。负值对误差有利。区间只在重点组对 ADE、Energy、速度做 1000 次场景重采样，先平均种子，另有 per_seed。空行或空区间表示缺证据。某组无观测不会出现，不能填零。多重比较与源日志聚类需在确认阶段另做。
