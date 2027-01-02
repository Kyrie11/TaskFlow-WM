# TaskFlow 实验操作手册

在已有仓库、原训练环境中运行。默认根目录是 /data0/senzeyu2/TaskFlow-WM，沿用原数据、索引和模型。仓库只需同步代码。服务器要保留原有 round29、round30 源权重、训练配置、验证场景表、原始数据与索引。上传的评估包不包含这些权重。

## 1. 更新代码

在本地 V31 仓库根目录运行。补丁与完整源码是二选一。命令假定补丁放在仓库上一级。提交前检查暂存区，避免加入个人文件。

```bash
git apply --check ../TaskFlow-V32.patch
git apply ../TaskFlow-V32.patch
git add RUN_V32.md scripts/flow30.py scripts/flow32.py scripts/start32.sh tf32 tests/test_round32.py
git diff --cached --stat
git commit -m "Separate resource forecasts, bounded updates and renewal interventions"
git push
```

## 2. 串行启动

服务器先进入原仓库和原环境。同一根目录只启动一个队列，队列内部并行。与旧流程共享 round30、round31 的锁。下列命令按顺序执行。

```bash
cd /home/senzeyu2/code/TaskFlow-WM
git pull --ff-only
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export GPUS=0,1 JOBS=8 WORKERS=1 TRAIN_BATCH=32 PROBE_BATCH=12
bash scripts/start32.sh plan
bash scripts/start32.sh audit
bash scripts/start32.sh all
```

单卡把 GPUS 改为 0。JOBS 是每卡进程上限，允许 1 至 8，重复 GPU 号会被拒绝。两卡最多 16 个工作进程。主训练与对照并行，单进程内的重放条件逐一评估。旧探针每卡最多一个，时间窗统计每卡最多两个。显存随采样、重放和批大小变化。如遇 CUDA OOM 或吞吐下降，优先改 JOBS=4，保持批大小，直接重跑 all。不要用多份启动器填卡。TRAIN_BATCH 会进入新实验的指纹，原 BATCH=32 和 EVAL_BATCH=8 固定。每个作业的 done.json 含耗时与 PyTorch 峰值分配量。

- plan 只展示并发和安排。audit 校验已有来源。recover 仅复用或重做三个旧探针并计算三域持续性，不训练新模型。
- all 先完成上述六项，再排 36 个验证作业。10 个分支各三个种子，加三次 latent 和三次重放。首次完整包预期 42 项。保留 92 场景选择轮次，367 个验证场景只评估。复用通过签名和哈希校验的结果。无效旧作业会改名存档。
- all 自动打包。失败时检查 runs/round32/logs 和 latest.json，缺项不作为零分。已有 confirm 标志时会同时检查复核结果。
- confirm 必须在 all 后单独串行执行，需先看验证门槛。它对已有验证权重和 latent 跑 ID、OOD 两域 66 项，累计 108 项，不重新训练。旧数据已经反复用于开发，论文最终确认另需未用于设计的场景。
- pack 可独立重复打包。不要同步服务器结果到 Git。

```bash
# 仅在验证结果值得跨域复核时执行
GPUS=0,1 JOBS=8 bash scripts/start32.sh confirm
```

## 3. 阅读结果

- probe/summary.csv、selector.csv、value.csv 分别对应前缀探针、五折整场选择和经验上限。包含各种子的原表和权重。
- continuity.csv 同时报告按车计数与场景均值。先看 clean_start 中 continuous_through，再看 persist_risk5 中 continuous_plus5。stays_empty5 排除后续角色回归和未知。loaded_empty 的地图划分用于检查车道变化，不能直接推出驾驶动机。
- levels.csv、paired.csv、identity.csv、gates.csv 为分数、配对差值、身份 Brier 相对 CV 与保持的差值、探索性门槛。差值为左减右。Top-1 越高越好。除 actor 数和描述量外，主要损失越低越好。路径与代价单位 m。pair 仅对完整三种子给区间。每个组对有该组的场景等权。OO、AA、ab、lost、entry 为事后诊断，不可作选择器输入。
- soft 是预先指定的主试验，首先对 latent 和 cv。plain 检验新增容量，dense 去掉资源门，fixed 固定参考更新率，scalar 以连续速度变化驱动，switch 采样更新，blind 弱化压力归属，instant 去掉额外旧车缓存，product 拆分投影内的新旧压力配对。soft: 前缀表示验证阶段同权重干预，和重新训练的分支分开解释。
- 路径改善需至少 0.5%，或近距代价 MAE 改善至少 2%，相应区间上端小于零且至少两颗种子改善。同时 guard 要求路径恶化的区间上端不超过基线 0.5%，近距 Brier 不超过 +0.001。先看 guard，再看 path_win 或 cost_win。脚本只列标志，不自动挑选新分支。若无通过者，先回传 all 的包。规划收益另验。
- replay 用同一个已训练 Hybrid 生成的事件带固定更新时刻。none、local、refresh、both 构成二乘二，interaction 是 both−local−refresh+none。role、anchor 单独更新绑定或参考，keepGRU、keepXi 分别保护两类局部状态，center 仅改速度参考项，noExec 关闭执行差量。检查 fidelity 与 invalid。重放导致资源不再可用时，不能把差异当作可执行策略收益。
- 独立代价表可用 python -m tf32.decision actions.csv --models latent soft --out regret.csv 评估。字段 episode,tick,action,supported,reference,latent,soft。每次至少两个共同支持且都有独立参考的候选，成本越小越好。无此数据就不执行，不能用模型自己的输出充当参考。

## 4. 最后打包

```bash
bash scripts/start32.sh pack
```

上传命令打印的 upload 目录中的全部 R32-report-*.zip 和 R32-scenes-*.zip。路径写入 /data0/senzeyu2/TaskFlow-WM/runs/round32/latest.json 的 folder。若只想先发小包，优先发所有 report 分包。旧场景无需重传。包不含训练权重。打包有缺项会退出非零并保留清单和可读日志。
