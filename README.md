# TaskFlow-WM v25

先读 [操作单](docs/RUN_NEXT_V25.md)、[R15 研究记录](docs/TaskFlow-WM-R15.md)、[证据图](docs/R24-evidence.png) 和 [累计方案矩阵](decisions.csv)。本轮新增 tf25、scripts/flow25.py、scripts/start25.sh 与 research/round15。保留旧版模块以便读取冻结检查点。包中不含原始 WOMD 与权重。V25 需要原服务器的真实数据冒烟和训练。

复核时把 R24 分包解压到同一目录 R24_ROOT，内含 round24 和 round23。R23_ROOT 是上轮解出的 jobs、paired.csv 所在目录。用实际路径替换命令中的目录名。

```bash
python -m tf25.recheck R24_ROOT R23_ROOT research/round15
python research/round15/extra.py R24_ROOT R23_ROOT
python research/round15/figure.py R24_ROOT
python research/round15/test_cpu.py R24_ROOT R23_ROOT
```

以下为历史版本说明。

# TaskFlow-WM v24

从 [V24 双卡操作单](docs/RUN_NEXT_V24.md) 开始。参见 [R14 研究报告](docs/TaskFlow-WM-R14.md)、[证据图](docs/R23-evidence.png) 和 [累计方案矩阵](decisions.csv)。新增 tf24、scripts/flow24.py、scripts/start24.sh 与 research/round14。保留 V23 源码指纹。未附服务器原始数据与模型权重。V24 模型需要在原服务器进行真实批次检查和训练。

复核 V23 时将 report 文件与 jobs 目录置于同一根目录，然后从项目根目录执行以下命令，将 /path/to/r23 换成该目录。

```bash
python -m tf24.recheck /path/to/r23 research/round14
python research/round14/focal.py /path/to/r23
python research/round14/figure.py /path/to/r23
python research/round14/test_cpu.py /path/to/r23
```

以下为历史版本说明。

# TaskFlow-WM v23

先读 [V23 双 A30 操作单](docs/RUN_NEXT_V23.md)、[R13 研究记录](docs/TaskFlow-WM-R13.md) 与 [方案备选矩阵](decisions.csv)。新增 tf23、scripts/flow23.py 和 scripts/start23.sh，保留旧源码以核对父模型。research/round13 内有 V22 的独立配对复核表、制图与 CPU 测试。服务器训练依赖原有真实数据和旧权重。下方为历史说明。

# TaskFlow-WM v22

请从 [V22 双 A30 操作单](docs/RUN_NEXT_V22.md) 开始。参见 [R12 研究报告](docs/TaskFlow-WM-R12.md) 和 [累计矩阵](decisions.csv)。本轮新增 tf22、scripts 下的 22 版工具和 research/round12。保留旧版代码作权重复用。没有随包提供原始数据、训练权重或 V22 训练结果。下方为历史说明。

# TaskFlow-WM v21

请使用 [双卡操作单](docs/RUN_NEXT_V21.md)、[研究报告](docs/TaskFlow-WM-R11.md) 与 [方案矩阵](decisions.csv)。新代码在 tf21 和 scripts，V20 复核代码及配对表在 research/round11。未附原始 WOMD、检查点、V21 训练结果或模拟数据。下方为历史说明。

# TaskFlow-WM v20

请按 [RUN_NEXT_V20.md](docs/RUN_NEXT_V20.md) 操作。见 [R19 研究报告](docs/TaskFlow-WM-R10.md) 和 [累计方案矩阵](decisions.csv)。代码位于 tf20、scripts/flow20.py、scripts/check20.py、scripts/start20.sh。R19 复算和自测位于 research/round10。本包保留原 tf19 与 taskflow 以验证旧权重。无 V20 训练结果。以下是历史版本记录。

# TaskFlow-WM v19

请先阅读 [服务器操作单](docs/RUN_NEXT_V19.md)、[R18 结果和 V19 研究报告](docs/TaskFlow-WM-R9.md) 与 [累计决策矩阵](decisions.csv)。新增 tf19 和 scripts 目录中的 flow19.py、start19.sh、check19.py。R18 复算见 research/round9。未随包提供原始数据、仿真结局或 V19 GPU 结果。下方为旧版记录。

# TaskFlow-WM v18

从 [V18 服务器操作单](docs/RUN_NEXT_V18.md) 开始，参阅 [R17 复核与研究报告](docs/TaskFlow-WM-R8.md) 和 [方案矩阵](decisions.csv)。新增 tf18、scripts/flow18.py、scripts/check18.py 和 scripts/start18.sh。研究脚本和复算表放在 research/round8。原始数据、外部训练权重与 V18 GPU 实验结果未随包提供。下方为历史记录。

# TaskFlow-WM v17

先看 [v17 运行说明](docs/RUN_NEXT_V17.md)、[第七轮报告](docs/TaskFlow-WM-R7.md) 和 [决策矩阵](decisions.csv)。本轮使用真实 WOMD，新增入口 scripts/flow17.py 和 scripts/start17.sh。代码包未附训练数据、GPU 测试结果或人工标签。R16 复算及代数自测见 research/round7。下方是历版记录。

# TaskFlow-WM v16

本轮运行入口见 [操作单](docs/RUN_NEXT_V16.md)，机制判断见 [第六轮分析](docs/TaskFlow-WM-R6.md)。默认保存到 /data0/senzeyu2/TaskFlow-WM。以下为旧版说明。

# TaskFlow-WM V15 真实 WOMD 任务实验

优先看 [操作单](docs/RUN_NEXT_V15.md)、[研究报告](docs/TaskFlow-WM-R5.md)、[选型矩阵](decisions.csv) 及 [V14 复算结果](research/round5/out)。运行 bash scripts/start15.sh 启动真实数据筛查。旧版实验入口仅用于存档复现，V15 不生成交通场景。

# TaskFlow-WM V1.4 与 V2d 受控实验

本轮入口为 [操作单](docs/RUN_NEXT_V14.md)、[第四轮报告](docs/TaskFlow-WM-R4.md)、[选型矩阵](decisions.csv) 和 [复算结果](research/round4/out)。保留旧版入口与实验。当前只实现短时物理预测、显式响应和独立任务推断探针，完整任务发现、耦合事件和规划仍待验证。

# TaskFlow-WM V1.3 / V2c 前置诊断

请先看 [下一轮实验操作单](docs/RUN_NEXT.md)、[第三轮验收](docs/TaskFlow-WM-review.md) 和 [选型记录](decisions.csv)。新实现保留旧模式。以下为旧版说明，实验状态和并发安排以新操作单为准。

# TaskFlow-WM — V0/V1 research pilot (0.1.0)

本仓库只实现论文 v0.3 约定的 V0、V1 及 resource-relative response pilot。**不实现 V2–V4 的任务后验、持续任务 core、动态 goal set、事件切换、reset、ELBO、支持子空间迁移或 planner。** 这些仍是下一阶段研究设计，而非本版本已实现的创新。参见 [设计与接口](docs/DESIGN.md)、[备选与下一阶段](docs/ROADMAP.md)。

## 0. 服务器准备

将 ZIP 内容解压到 Git 仓库根目录，提交代码（不要提交数据/checkpoint）。建议 Python 3.10/3.11、Linux x86_64、独立 conda 环境。PyTorch GPU wheel 与服务器驱动匹配；以下默认用 pip 选择的 wheel，若机器已配好 CUDA PyTorch，可跳过 torch 安装。

```bash
cd /home/senzeyu2/code/TaskFlow-WM
conda create -n taskflow-wm python=3.11 -y
conda activate taskflow-wm
python -m pip install -e .
python -m pip install -r requirements-womd.txt
python -m pip install --no-deps waymo-open-dataset-tf-2-12-0==1.6.4
python -c "import torch; from waymo_open_dataset.protos import scenario_pb2; print(torch.__version__, torch.cuda.is_available(), scenario_pb2.Scenario.DESCRIPTOR.full_name)"
nvidia-smi
```

不使用 TensorFlow 或 JAX 执行训练，也不需要 Waymax 的 TFExample 转换；只依赖官方 Scenario protobuf 定义。若官方 wheel 在你的平台不可用，请提供平台、Python 与报错，不能改用不同格式数据冒充 Scenario。本地已验证 1.6.4 proto + protobuf 4.x 导入及模拟 TFRecord 解析。

## 1. 首先跑 CPU smoke

```bash
bash scripts/run_smoke.sh runs/smoke_v01
```

执行 10 个测试、7 个模式的小规模两 epoch toy 训练、factual evaluation、N/F/Z、观测 pilot、成对比较。每次重跑请换输出目录，避免错用 checkpoint。toy 只验证链路/约束，不是论文实验结果。测试输出在 runs/smoke_v01/tests.log。若缺 proto 或 CRC 包，相关可选测试会 skip，其余应通过。

## 2. WOMD 数据准备：先 2k/400 条 raw record

```bash
export WOMD=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
find "$WOMD" -type f | head
python -m taskflow.prepare --root "$WOMD" --out data/womd_debug \
    --max-train-records 2000 --max-validation-records 400 \
    --holdout-layout junction --seed 17
cat data/womd_debug/manifest.json
```

自动递归查找 training/validation TFRecord，排除 training_20s 和 interactive 分支，读取 91 帧 10 Hz Scenario。官方训练部分按 scenario id 哈希划分 train/val（90/10），junction 从训练完全排除；官方 validation 划为 test_id 与 test_ood。官方 testing 无标签，不读。junction 为距离初始 Ego 40m 内的相交中心线候选，并非地图真值交叉口分类。数据候选仅依据 anchor=10 的跟踪状态；排除缺失 Ego 后续状态、无其他车辆、异常时钟。其他车辆只以 anchor 当前有效且距离 <=100m 选择，不要求其未来完整。记录筛除类别和最终分片数。本版不处理行人/骑行者及动态进入视野的 agents。地图为空时资源 null。

如果 train/val/test_ood 太小，增加 raw 记录，不要在已写好的数据目录重复 prepare。正式 pilot 推荐 30k raw train/5k raw val 起步：

```bash
python -m taskflow.prepare --root "$WOMD" --out data/womd_pilot \
    --max-train-records 30000 --max-validation-records 5000 \
    --holdout-layout junction --seed 17
```

默认每 scene 32 agents，256 lane segments，32 conflict points。mmap 分片每 128 scenes；不压缩 state/valid，估计每万 scenes 约 0.8 GB 量级（以实际 du 为准）。全量可将两个 max 参数设 0，但先检查空间、速度与筛除率。不要将 raw records 误认为实际 train 样本数。

## 3. GPU debug：单个 V0 与 V1

```bash
DATA=data/womd_debug BASE=runs/debug_v01 DEVICE=cuda \
MODES="relative hybrid" EPOCHS=2 BATCH=8 WORKERS=2 SAMPLES=2 MAX_SCENES=100 \
bash scripts/run_womd_pilot.sh 2>&1 | tee debug_v01.log
```

此步骤也会做观测 response pilot、配对模拟器迁移；若 GPU OOM 将 BATCH 减为 4 或 2，先用同样配置做所有模式。若 CPU loader 资源耗尽，WORKERS=0。若 CUDA 未安装，可以 DEVICE=cpu 做非常小的调试，并非正式训练建议。

## 4. 正式第一轮对比

```bash
DATA=data/womd_pilot BASE=runs/pilot_seed17 DEVICE=cuda \
SEEDS="17" EPOCHS=12 BATCH=16 WORKERS=4 HORIZON=10 EVAL_HORIZON=20 SAMPLES=4 \
bash scripts/run_womd_pilot.sh 2>&1 | tee pilot_seed17.log
```

七个模式/一个 seed 初筛。默认前 2 epoch 只训练 1 步，之后 1 s free rollout，评估 2 s；全部模型相同 GRU/attention/head 结构与参数数量。检查训练曲线后可用 HORIZON=20 将训练 rollout 增至 2 s。对比模型保持共同设置。正式统计至少 3 seeds (17/29/43)；不使用 test 指标选超参数。资源 pilot 若不通过，不先进入 V2。

```bash
DATA=data/womd_pilot BASE=runs/pilot_three_seeds DEVICE=cuda \
SEEDS="17 29 43" EPOCHS=12 BATCH=16 WORKERS=4 HORIZON=10 EVAL_HORIZON=20 SAMPLES=8 \
bash scripts/run_womd_pilot.sh 2>&1 | tee pilot_three_seeds.log
```

脚本检查已有 best.pt 并跳过对应训练，不能将更改超参数后的试验写在旧 BASE。中断训练无 optimizer resume：删除/更换该 mode 目录后从头训练，确保整组可比。日志中包含 manifest SHA256；factual evaluator 验证训练与评估数据一致。合成 toy 使用不同 seed 从独立规则生成，WOMD 模型没有在 toy 反事实标签上训练。

## 5. 可单独运行的模块

```bash
python -m taskflow.train --data data/womd_pilot --out runs/single_hybrid --mode hybrid --epochs 12 --device cuda
python -m taskflow.evaluate --data data/womd_pilot --ckpt runs/single_hybrid/best.pt \
  --out runs/single_hybrid/test_ood --split test_ood --horizon 20 --samples 8 --device cuda
python -m taskflow.evaluate --data data/womd_pilot --ckpt runs/single_hybrid/best.pt \
  --out runs/single_hybrid/logged_ego_diagnostic --split test_id --horizon 20 --samples 4 --logged-ego --device cuda
python -m taskflow.pilot --data data/womd_pilot --out runs/support_05 --horizon 5 --device cuda
python -m taskflow.pilot --data data/womd_pilot --out runs/support_20 --horizon 20 --device cuda
```

logged-ego 仅用于诊断强制 replay 状态与动力学积分漂移；不使用它作为主要闭环结果。注意整个 factual eval 的 Ego 是外生回放代理；没有在线 ego planner，不能称为完整交互规划闭环。

## 6. 下一轮请上传的文件

```bash
python scripts/collect_results.py --run runs/pilot_seed17 --out runs/pilot_seed17_results.zip
```

结果包只收集 metrics.json / scenes.csv / train history.jsonl / config.json / paired CI / observable pilot.json / environment.txt / data_manifest.json / data_audit.json，不打包 raw data/checkpoints。另附 debug_v01.log 或 pilot_seed17.log（如果报错提供完整 traceback），以及 nvidia-smi 输出、每个 split 实际数量、GPU 显存/耗时。下一轮优先据此检查下表，再决定 V2。

## 指标 / 读数

| 文件 | 重点读数 | 判读 |
|---|---|---|
| test_id, test_ood/metrics.json | ADE/FDE, joint minADE, energy, 0.5/1/2s 速度与位置误差 | factual 轨迹与分布质量，非因果 |
| metrics.json | OBB collision tick fraction、map-centerline distance>4m、ego replay ADE、延迟 | 诊断物理/地图代理，非官方 WOSAC 或 safety certification |
| reactive_toy/metrics.json | R follower velocity MAE、R direction accuracy、T/D/R gap MAE、early_non_ego_state_max_abs | 合成受控干预的响应反方向/幅度/时滞；须同时看到 truth_R 非零 |
| observational/pilot.json | 0.5/1/2s 的 agent motion 误差（分别运行）、support cells eigenvalues、support fraction、支持区内误差 | 条件关联和动作覆盖；不识别真实因果响应 |
| paired/*.json | candidate - relative，scene-cluster paired bootstrap 95% CI | 负的误差差值优；方向准确率相反；多随机种子另行汇总 |

不要把 toy 数值、观测性 ridge 的 slope 或 held-out layout 单独作为跨场景因果迁移结论。更多门槛和软件边界见 docs/DESIGN.md。

## V1.1 and V2a (new)
See [docs/V11_V2A.md](docs/V11_V2A.md) for the seed-17 audit, new modes and exact staged WOMD commands. Run `bash scripts/run_v11_smoke.sh runs/smoke_v11` first. Original model modes and checkpoint shapes remain compatible. The V2a restricted geometry/controller experiment is not full task discovery; do not equate its binding with learned driver intent.
