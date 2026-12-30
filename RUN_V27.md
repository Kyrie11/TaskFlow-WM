# TaskFlow-WM V27 · 运行与判读

以含有 scripts/export_conflict27.py 和 tf26 的本次上传版为起点。不要将代码包里的副本覆盖服务器的数据和运行目录。新增 Python 模块仅为 tf27，历史 taskflow 与 tf20 至 tf26 的源码不变。全量代码包与 Git 补丁二选一。

## 本地应用

把补丁放在本地仓库的上一级。先检查工作区，对已有同名改动先合并。补丁不涉及原来的论文或数据。

```bash
git status --short
git apply --check ../TaskFlow-V27.patch
git apply ../TaskFlow-V27.patch
git add tf27 scripts/flow27.py scripts/start27.sh scripts/pack27.sh tests/test_round27*.py pyproject.toml RUN_V27.md
git commit -m "Add V27 recurrent resource tasks, prefix route cache and paired tests"
git push
```

## 服务器准备

使用已运行 V26 的 Python 环境。原料为 data/womd_v11_matched、runs/index15、runs/round22/matched/jobs/main/refresh-maint_* 和 runs/round25/jobs/offset_*、strong_*。没有原始 Scenario 或 Waymo protobuf 环境也能跑主线。路径指向已迁移的数据，脚本不会移动或删除旧文件。

```bash
cd /home/senzeyu2/code/TaskFlow-WM
git pull --ff-only
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export GPUS=0,1 JOBS=2 WORKERS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python tests/test_round27.py
bash scripts/start27.sh plan
bash scripts/start27.sh doctor
```

JOBS 是每张卡的进程数。先用每卡 2 个，观察峰值显存、CPU、吞吐和日志中的 peak_mb 后调整。训练时新主干全量反传，旧实验的显存占用不适用于本轮。卡号是当前机器可用的物理编号，队列内每个子进程只见一张卡。单卡示例为 GPUS=0 JOBS=1 bash scripts/start27.sh smoke。

## 主线和资源预计算可同时启动

终端 A 按顺序执行。smoke 用单种子极小批次检查各臂。pilot 完整训练种子 17 的 context、fresh、value、hybrid。resume 跳过通过指纹、校验和与文件清单检查的任务，补完验证集。all 等价于先冒烟再跑全验证。若要先判断是否值得扩大，跑完 pilot 就可打包，单种子阶段只有描述统计。

```bash
bash scripts/start27.sh smoke &&
bash scripts/start27.sh pilot &&
bash scripts/start27.sh resume
```

终端 B 可与 A 并行，只用 CPU 生成有向路径缓存。用与最初预处理相同的 WOMD 版本、文件集合和随机种子。脚本根据 manifest 记录数扫描 training 和 validation，按 scenario_id 与 track slot 严格核对，找不全会停止。默认 raw 路径如下。无需人工 labels。

```bash
cd /home/senzeyu2/code/TaskFlow-WM
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export WOMD_ROOT=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
bash scripts/start27.sh routes
```

A 完成后，检查验证集的 paired.csv.gz 和 summary.csv.gz，再按固定清单做跨域复核。support 为 CPU 诊断，和主线共用锁，应串行。历史测试集已被反复观察，视为复核队列。若中断，重新执行未完成的命令。激活 replicate 后，resume 会继续复核。

```bash
bash scripts/start27.sh support &&
bash scripts/start27.sh replicate
```

B 完成后可运行有向路径对照。建议与 A 的 GPU 任务串行，以免两个队列同时占满两张卡。若要并行，从启动时就给两队列分配不同卡，各自 GPUS=0 或 GPUS=1。linked 的 hybrid 同样重训，在相同对照样本上评估。数据缓存位于 runs/round27_routes，主线与路径对照分别写入 runs/round27 和 runs/round27_linked。

```bash
TF_ROUTES=1 bash scripts/start27.sh all &&
TF_ROUTES=1 bash scripts/start27.sh replicate
```

主线 23 臂 × 3 种子，共 69 个验证作业、84 个复核作业。路径对照再增加 6 个验证作业和 12 个复核作业。训练使用 2 秒，路径对照额外测到 8 秒，读取原始 91 帧 mmap。无可用候选或缺少有效轨迹时，核对分母，不能将空集解释为成功。每个训练臂独立写日志、权重和检查摘要。检查点文件沿用 head.pt 文件名，主干重训组存完整网络，旧基线校准组只存增量头。

## 最后只要一条打包命令

```bash
bash scripts/pack27.sh
```

先等相应队列释放锁。上传末行 R27_upload_ 时间戳目录内所有 ZIP，每个分卷独立可解压。只包含压缩的逐场景指标、摘要、任务指纹和日志尾部，不带原始场景或模型权重。仅跑主线也能打包。任务不齐仍输出已完成的结果和缺项清单，partial=True 时退出码为 1。验证已齐且没有启动 replicate 时，完整性只覆盖验证集。请保留旧目录以便恢复。若旧版本和新代码混跑，核验 code 和 signature，不能修改指纹绕过检查。

## 复现本次审计，可选

源文件放到同一目录。输出目录与训练分开。第一步只读参考文件，第二步用候选比对。labels.ndjson 是这 79 行的回顾性代理，无法用作其他抽样批次的专家标注。旧 graph_report.py 需要另一种候选结构及实际 in_crop 信息，不要将新数据直接重命名给它。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
A="$TF_HOME/runs/audit27"
mkdir -p "$A"
python -m tf27.reference "$A/reference.ndjson.gz" "$A/blind.jsonl"
python -m tf27.audit "$A/reference.ndjson.gz" "$A/blind.jsonl" "$A/candidates.ndjson.gz" "$A"
python -m tf27.replay "$A/reference.ndjson.gz" "$A/blind.jsonl" "$A"
python -m tf27.verify_links "$A/reference.ndjson.gz" "$A/blind.jsonl" "$A"
python tests/test_round27.py --all
python tests/test_round27_recorded.py "$A/reference.ndjson.gz"
python tests/test_round27_horizon.py "$A/reference.ndjson.gz"
```

最后两项利用该批真实记录测试代码路径，不将其纳入基准训练。小型数组测试只检验数值与接口。报告中普通差值为左减右，四项交互为第一项减第二项再减第三项加第四项。优先看场景配对差值、各个种子、尾部敏感性、置信区间和有效样本量。
