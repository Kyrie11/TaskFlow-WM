# TaskFlow-WM 第四轮之后的操作单

工程根目录含 pyproject.toml。建议将 ZIP 解压到独立目录，保留旧权重和数据。沿用服务器原环境。执行本文件的顺序为先复测、后小批量筛选、再确认。旧操作单仍可复现 V1.3。

## 本轮最小运行清单

优先依次做第 1 节环境检查、第 2 节地图探针和固定权重复测、第 3 节单卡扫描、第 4 节控制筛查。确认批量和物理基线后，只需再跑下面四个响应模型的一种子筛查。第 5、6 节用于复算本地实验或扩展验证，不要求全部重跑。不要同时启动完整版和筛查版。

```bash
# 完成第 1–4 节相应设置后执行。确认时改用新的 BASE 和三个种子。
GPUS="0 1" JOBS_PER_GPU=2 WORKERS=2 BATCH=32 EVAL_BATCH=8 SCENE_BATCH=8 \
 SEEDS=17 MODES="v14_surface_off v14_context v14_linear v14_front_linear" \
 BASE=runs/s14_min bash scripts/next14.sh surface
```

如每张卡只有一个空闲槽或集群已分配单卡，按实际可见编号改 GPUS 与 JOBS_PER_GPU。所有 V14 和 V2d 机制配置当前统一用完整五帧回归。若控制筛查改选 VA，不要把现有机制组记为 VA 结果。应先给所有比较模式统一更换初态并记录新代码版本。

## 1　设置与检查

```bash
# 在新工程根目录执行。旧工程只读。
OLD=/home/senzeyu2/code/TaskFlow-WM
export DATA="$OLD/data/womd_v11_matched"
export ROOT=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset BASE MODES OBJECTIVE EPOCHS BATCH SEEDS GPUS JOBS_PER_GPU
mkdir -p runs
test -f "$DATA/manifest.json"
python -c 'import taskflow,torch;print(taskflow.__file__,torch.__version__,torch.cuda.is_available())'
python -m unittest discover -s tests -v
nvidia-smi
```

检查导入路径确实在新目录。测试中故意模拟单个工作进程失败，最终应以 unittest 的 OK 为准。WOMD 读取依赖原环境的 Scenario protobuf。新训练和评估只需原依赖。第四轮归档复算另需 pandas，旧 pointer 探针另需 SciPy。所有新实验用新的输出目录。不要将原结果 ZIP 当作检查点。

## 2　P0，先处理地图与固定权重

### 地图，CPU 可与下方 GPU 任务独立执行

```bash
python scripts/probe_graph.py --root "$ROOT" --records 500 --seed 17 --out runs/graph14 --export
python -m json.tool runs/graph14/graph.json
python -m taskflow.resource_probe --data "$DATA" --device cpu --workers 2 --batch-size 32 --out runs/roles14.json
```

graph.json 报 current / successor / broad / distance 的检索漏斗、原 broad 候选在裁剪中的保留率，以及按 65 m 路径搜索的截断率。distance 每车最多展开 128 个路径前缀，保留和四跳版的对照。只有 training 的原始记录，原来留出的路口另报。小规模先检查路径是否正确，关键分层阳性不足时用新的输出目录加大 records。roles14.json 复核训练输入当前车道对的漏斗。二者尚未接到同一个训练前端。

只把 blind.ndjson 中的场景和车对交给标注者，结合原始地图、车辆可见历史独立判断。不要向其显示 local_candidates.ndjson。预先固定抽样分层及规则。可观察的多解路径标成集合，空列表是确实无冲突，null 是不能判定。交点用 [小车道ID,大车道ID,沿小ID车道排序的交点序号]，从 0 开始，先标交点和车道对再映射序号。可接受多解示例为 {"scenario_id":"mock","track":7,"stratum":"turn","acceptable":[[10,20,0],[11,20,0]]}。保存为独立的 labels.ndjson。阴性和未知都保留，不能只标命中样例。

```bash
python scripts/graph_report.py --candidates runs/graph14/local_candidates.ndjson --labels labels.ndjson --k 8 > runs/graph14/score.json
```

旧版导出没有 variants 时用旧 score_graph.py 仅测 broad 或重新导出。上面的粗筛通过也只代表检索。不存在独立标注就只返回 graph.json 和 roles14.json，不能把空标注当作零召回。区域、入口、出口和时序 ID 仍需单独真值。逐场景候选与原始数据保留在服务器。

### 旧权重配对复测

```bash
# 第一遍先测一个种子。旧 runs 下需要 v13_mechanism、v13_free_binding 及其 toy 和 best.pt。
CUDA_VISIBLE_DEVICES=0 SEEDS=17 SCENE_BATCH=8 bash scripts/recheck14.sh "$OLD/runs" runs/frozen14_s17
# 确认后补另外两种子
CUDA_VISIBLE_DEVICES=0 SEEDS="29 43" SCENE_BATCH=8 bash scripts/recheck14.sh "$OLD/runs" runs/frozen14_rest
```

只测某一组可在命令前加 GROUPS14=mechanism 或 GROUPS14=free_binding。若旧 toy 缺失，可在独立目录重建相同 seed 17、16/8/64 场景的 toy，再使用软链接把新目录中的权重路径指向原 seed 目录。不要覆盖原数据。native 与旧结果先对齐。必要时用 SCENE_BATCH=0 运行串行参考。脚本产生同名后缀 _results.zip。

- mechanism 使用同一个 v11_exposure 权重。native、no_exp、broadcast、local、front、reverse、permuted 分别为原分发、关闭显式分支、去自身后仍进入注意力、只向本车读出提供、不经注意力且 Ego 为其直接前车、反向关系、有效非 Ego 槽循环错配。permuted 保留数值多重集，固定槽序会留下结构，不当成随机因果试验。
- free_binding 固定 v2b_feature_persistent 权重，分别切成原版、只留数值、只留身份、全刷新。若 native 与 anchor 一致，不能把重训收益归于推理时保持 ID。记录第一、第二跟车、前方车、平行车。固定权重改输入会产生分布偏移，须与重训并列看。

## 3　P1，先测吞吐，再选 batch

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/bench_v14.py --data "$DATA" --out runs/bench14.jsonl \
  --mode v14_local --workers 2 --batches 8 16 32 64 --warmup 8 --steps 40
```

单卡空闲时执行，输出训练步的 scenes/s、p50、p95、数据等待、显存 allocated 和 reserved。该程序不保留训练结果。可更换 v2d_persistent 复测最重几何。若 GPU 已饱和或大 batch 吞吐不增，选择较小值。大 batch 会减少每轮更新次数。先比较同训练预算下的基准质量，确认时同批量、同优化器、同更新数重跑候选和对照，不能用旧 batch 8 直接作论文配对。单卡扫描直接测 10 步训练和学习率 0.0005，阶段训练脚本另有两轮单步预热。

```bash
# 一次受控并发测试的示例。重复时将并发改为 1、2，保持相同的 8 个作业和 GPU。
GPUS="0 1" JOBS_PER_GPU=2 SEEDS="17 29 43 59" EPOCHS=3 BATCH=32 \
 MODES="v13_velocity_init v14_va" BASE=runs/bench_queue_j2 bash scripts/next14.sh components
```

依据 parallel_status.json 的最早开始、最晚结束、总完成数比较整个队列。建议先用每卡 2 任务、训练 batch 32、评估 batch 8、toy 场景批 8。GPU 不足时先调低 SCENE_BATCH 或设 BATCH_SAMPLES=0 关闭事实样本并行。若打开文件上限不足，可设 TFWM_MMAP_SHARDS=12。新 next14.sh 默认用同账户按 GPU 编号排队，需系统有 flock，集群已有管理器时可设 TFWM_QUEUE=0。旧脚本、手动命令、固定权重复测不会自动获取这把锁，避免同时占卡。不同 GPU 编号与 UUID 请保持一致。

## 4　P2，控制因子与响应头

```bash
# 在训练前清理可能覆盖配置的环境变量。示例为筛选，先跑首行训练，完成后看结果。
unset BASE MODES OBJECTIVE
export GPUS="0 1" JOBS_PER_GPU=2 WORKERS=2 BATCH=32 EVAL_BATCH=8 SCENE_BATCH=8
SEEDS=17 BASE=runs/c14_screen bash scripts/next14.sh components
# 确认时优先保留对照、VA、V、平滑项。可用 MODES 仅选入围模式与对照，用完整三种子重跑，避免把筛选与确认数据简单合并。
SEEDS="17 29 43" BASE=runs/c14_confirm bash scripts/next14.sh components
```

components 同为 Measurement，比较原始、仅 v+a、仅 κ、全 v+a+κ、全回归另屏蔽低速航向损失、全回归另加 0.02 归一 jerk²。若 VA 与 V 接近且横向更稳，另立采用 VA 的全组复验，避免只改候选。默认其余阶段暂用 V。可用 MODES 追加 v14_v 和 v14_a 单分量。先看 seed 43、移动和低速的 jerk 及 >8 占比，再看 2 s 近车和 Energy。

```bash
# 以下互为独立阶段。按结果逐个运行，不要求全开。
SEEDS="17 29 43" BASE=runs/s14 bash scripts/next14.sh surface
SEEDS="17 29 43" BASE=runs/r14 bash scripts/next14.sh recipient
SEEDS="17 29 43" BASE=runs/t14 bash scripts/next14.sh structure
```

surface 比较同掩码关闭、共享线性、上下文替代、条件线性、二次、直接前边界条件线性。recipient 比较 V、广播、局部、前边界、错配。structure 比较 V、名义量、去名义量的几何特征、刷新、只固速度、完整保持。必要时用 MODES 加入 v2d_bind 和 v2d_anchor。比较的默认主干与 V13 的 Robust 不同。每阶段根目录自动生成配对 CSV 和 _results.zip，保留日志、指标与运行配置，不含权重。脚本只用新目录。若训练完成后汇总被中断，可在**没有已生成同名 CSV**时单独调用 report14.py 并用 collect_results.py 打包，避免重训。

### 独立纵向规则复测

```bash
# 使用新 surface 阶段的 WOMD 权重在 CPU 上复测，第二个占位路径在 --stage 下忽略。
python research/round4/stress.py runs/s14 runs/s14 runs/s14_lag3 --stage --lag 3
python research/round4/stress.py runs/s14 runs/s14 runs/s14_lag0 --stage --lag 0
```

返回两套 stress.csv 与 stress_scenes.csv。若未执行 surface，可换成已完成的其他阶段目录。只读本地可信权重。每个世界 64 个新初态、同轨迹前缀，非线性间距控制替换原 toy 线性反馈，比较仿真分支后读取当前或 3 帧前的相对状态。该实验不覆盖横向、冲突或真实驾驶反事实。

## 5　复算本次附件和新增 CPU 探针

```bash
# ZIPDIR 内保留用户上传时的 v13_*.zip 名称
ZIPDIR=/path/to/v13_zips
D=runs/recomputed14
mkdir -p "$D"
python research/round4/audit.py "$ZIPDIR" "$D"
python research/round4/times.py "$ZIPDIR" > "$D/concurrency.json"
python research/round4/recipients.py "$ZIPDIR" "$D"
python research/round4/toy_identity.py > "$D/toy_identity.json"
python research/round4/map_cases.py > "$D/map_cases.json"
python -m taskflow.discovery_v2d > "$D/discovery.csv"
python research/round4/support.py > "$D/support.csv"
python research/round4/bench_reactive.py > "$D/batch_parity.json"
python research/round4/toy_train.py "$D/main" "$D/toy_train.csv" --workers 4
python research/round4/toy_train.py "$D/extra" "$D/toy_extra.csv" --extra --workers 3
python research/round4/toy_pairs.py "$D/main" "$D/extra" "$D"
python research/round4/stress.py "$D/main" "$D/extra" "$D" --lag 3
python research/round4/stress.py "$D/main" "$D/extra" "$D/lag0" --lag 0
```

工程内 research/round4/out 已附这批结果。audit.py 只针对原始 V13 存档。配对表 key 对照见 modes.csv，shape 表示严格配平，old 表示早期七模型单种子。bind_main1、bind_main2 分别为身份及锚点平均主效应，channels_main1、channels_main2 分别为通用及角色数值，交互项为差中差。relative_upper 为场景重采样相对差的 97.5 分位，只对适合比较的正基准有效。cross 区间额外重采样训练种子，仅作敏感性检查。HMM、受控响应头和支持域合成实验结果不可并入 WOMD 均值。

下一次优先返回 graph.json、若有的 score.json、roles14.json、固定权重结果、bench14.jsonl、控制组与 surface 结果、两套延迟的汇总表，另附实际批量、并发、显存和是否改变过路口分布。无须上传原始驾驶记录或权重。

## 6　新增的延迟分支

先将第 5 节两套 CPU 训练和 stress.py 都跑完，或直接查看已附结果。对前边界线性头固定网络权重，只改加入控制均值的显式响应。以下命令均为独立诊断。

```bash
python research/round4/lag_effect.py "$D"
for LAG in 0 3; do
  python research/round4/stress.py "$D/main" "$D/extra" "$D/frozen$LAG" --lag "$LAG" --frozen-lag
  python research/round4/stress.py "$D/main" "$D/extra" "$D/control$LAG" --lag "$LAG" --amplitude
done
python research/round4/frozen_pairs.py "$D"
python research/round4/toy_delay.py "$D/extra" "$D/delay" "$D" --workers 3
```

--frozen-lag 将前边界差分延后 3 帧。--amplitude 提供固定增益 2/3 和前三帧关闭后恢复原增益的两个对照。延迟分支在 rollout 起点清空缓存，缺少对应历史的显式项填零。它没有延后 GRU、当前资源、注意力和整个行为策略。以下实验比较重新训练的当前项、固定延迟、四时刻等权和学习式时延混合。

```bash
SEEDS="17 29 43" BASE=runs/lag14 bash scripts/next14.sh lag
for LAG in 0 3; do
  python research/round4/stress.py runs/lag14 runs/lag14 "runs/lag14_test$LAG" --stage --lag "$LAG"
done
```

时延分支在本次纯合成重训中出现负迁移。服务器预算有限时先做 surface，之后再复核这一组。v14_front_avg 对四个时刻取等权，缺失时刻填零。v14_front_mix 的 0、1、3、5 帧权重由当前公开上下文 softmax 给出。只有当前和缓存端都是 Ego 前边界、车道 ID 一致才保留对应项。短时受体变化仍可能造成无效，跨中断或车道别名不能用作可靠绑定。软权重不能直接解释为人类反应时间。模型依然在相同的 WOMD 日志上训练，这两种模拟器只做独立压力测试。后续专门研究延迟时，应另建不同反应参数的训练世界与封存世界。
