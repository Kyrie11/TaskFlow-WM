# TaskFlow-WM V29 运行与判读

本版基于本轮上传的 TaskFlow-WM(2).zip。保留 V28 及更早的实现与缓存。仅增加 tf29、启动脚本、测试和本文档，并在 pyproject.toml 中登记 tf29。沿用有界运动学和已处理的 matched 数据，不需要 labels.ndjson，不执行路口扫描。V29 没有在真实 WOMD 上训练过。

## 1. 将改动放入自己的 Git 仓库

如果使用增量补丁，将 TaskFlow-WM-V29.patch 放在本地仓库的上一级。在已同步本轮 V28、工作区无冲突的本地仓库根目录执行。完整源码 ZIP 是另一种交付，二选一。补丁保持旧文件的行尾，若本地版本不同，先核对 git apply --check 的报错，不要覆盖本地改动。

```bash
git status --short
git apply --check ../TaskFlow-WM-V29.patch && git apply ../TaskFlow-WM-V29.patch
git add pyproject.toml tf29/*.py scripts/flow29.py scripts/start29.sh tests/test_*29.py RUN_V29.md
git diff --cached --check
git commit -m "Test dynamic resource windows, pressure timing and lifecycle controls"
git push
```

## 2. 服务器运行顺序

继续使用之前能跑 V28 的环境。在同一终端设置变量。TF_HOME 指向包含 data、runs 两个子目录的根。默认两个 GPU 每张同时跑 2 个作业，每作业 1 个数据 worker。先用这个设置，检查显存峰值、CPU、磁盘和每 epoch 耗时，再尝试 JOBS=3 或 4。显存容量无法直接推算最快并发数。

```bash
cd /home/senzeyu2/code/TaskFlow-WM
git pull --ff-only
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export GPUS=0,1 JOBS=2 WORKERS=1
bash scripts/start29.sh plan
bash scripts/start29.sh doctor
```

doctor 核验 GPU、matched 数据清单、旧代码指纹、训练场景数及索引。依赖已有 data/womd_v11_matched、runs/index15 和 runs/round22/matched/jobs/main/refresh-maint_{17,29,43}/config.json。不要把 TF_HOME 设到 runs 内，也不需要迁移旧数据第二次。若失败，先解决报出的路径或版本差异。plan 不访问数据，不能代替 doctor。

**标准路径**依次执行下列命令。第一条自动小样本冒烟，随后 17 个模型各 3 个种子，共 51 次训练，自动打包验证结果。第二条核验所有验证任务的模型与摘要，加载相应最佳权重评估 ID 和 OOD，再自动打包。已有完整结果会复用。可以分两次执行，先看验证训练是否异常。若中途更改模型，需重做训练和评估。

```bash
bash scripts/start29.sh all && bash scripts/start29.sh replicate
```

无需另开终端给第二张卡发命令。调度器在阶段内并行，无依赖的 ID 和 OOD 任务共用一个队列。同一 round29 下有互斥锁，禁止同时启动 all、resume、replicate、pack。完整运行共 153 个正式作业，验证 93 张表，ID、OOD 各 84 张表。日志在 runs/round29/<phase>/<arm>_<seed>/log.txt。总日志位于 runs/round29/*.log。冒烟结果单独存储，不参与汇总。

**算力有限时**先用下面两条，随后仍可用标准路径补齐。pilot 只做 seed 17 的 center、pairNow、clock、window、life、soft 六个验证作业，不足以得出结论。

```bash
bash scripts/start29.sh smoke && bash scripts/start29.sh pilot
```

**中断续跑**在故障修复后执行下面一行。resume 复用符合签名和文件哈希的完整作业，重新开始中断的单个作业，原目录添加 .old. 时间戳。已有同版本复制标记时 resume 也会继续测试。replicate 会跳过完成项。第一次冒烟未通过时应先重新运行 smoke。

```bash
bash scripts/start29.sh resume && bash scripts/start29.sh replicate
```

## 3. 判读顺序

训练固定 12 轮，AdamW 初始 0.0008，余弦调度下限 0.00008，梯度裁剪 2。验证池按场景键哈希顺序预留 92 条选模，用等权 ADE 与四样本路径能量选 epoch。最终验证表排除这些键，ID 和 OOD 不参与选模。正式评分 8 条轨迹，承接 V28 双轴半尺度。比较应在 V29 内完成。done.json 包含 curve、selected、monitor_keys、peak_mb 和文件校验信息。

| 先看哪些对照 | 要排除的解释 | 主要看什么 |
|---|---|---|
| context、latent、hybrid、center | 训练失稳或连续控制已足够 | 各种子曲线、all 的 path_energy、risk19 的 mc_ibs |
| pairNow 对 pairCtx、pairMem | 额外网络容量、固定 ID 已足够 | 同上，加 riskXY、tight_eligible |
| pairNow 对 clock、uniform | 仅靠通用时钟或三个控制分支 | path_energy、mc_ibs、timing.csv.gz、noMix、constant |
| bridge 对 pairNow | 刷新过快丢失仍有用的旧前车 | bridge_used、aligned_open、all_open_exits、全体 |
| joint 对 pairNow，window 对 joint | 只靠后车特征或更多网络容量 | two_sided、physical、phys_ibs、path_energy、noWindow |
| delta 对 window | 可见 Ego 加速度的确定性变化无增量价值 | delta_norm、zeroDelta、flipDelta、tight_eligible、rear_ego |
| physRead 对 window，physMix 对 physRead | 只靠辅助监督，或车道代理足够 | phys_head_ibs、phys_gap、phys_ibs、path_energy、laneGate |
| life 对 soft 及 window | 只是平滑和记忆 | phys_ibs、path_energy、noLife、noDeadline、newAge |

timing.csv.gz 汇总 timing_gain 和 phys_timing_gain。逐对象保持模型自己的最终事件概率，把允许发生事件的第 3 帧到末帧的概率质量均分，计算均分时间分布的 IBS 减模型 IBS。正值表示学习到的发生时间形状有额外价值。该诊断没有使用真实终点概率，不等同于胜过拟合过的全局时间分布。clock 用训练损失学习统一的控制门，头的评分依然针对保留的场景预测头。确认门是否帮助轨迹要比较控制后的输出。

summary.csv.gz 为逐种子场景平均。paired.csv.gz 为左项减右项，按场景配对，先平均种子，再抽场景 2000 次。误差越低越好，timing_gain 越高越好。不要将 OOD 反复选模当独立验证。无完整三种子面板的对照自动跳过。部分任务失败可打包诊断。压力开始、解除分组由初始状态区分，组内包括未发生事件的对象。aligned_open 和 exit_open 使用事后结果，只用于解释。

## 4. 最后打包

all 和 replicate 已各自动生成一次包。需要重新打包，或希望把失败日志也带回来时，在当前队列停止后执行这一条。部分结果会生成包并返回非零退出码，仍会打印位置。核对最新清单的 phases、partial、complete 和 missing。完整结果应为 153/153，partial 为 false，phases 包含 val、test_id、test_ood。只跑 all 时 51/51 仅代表验证阶段完整。

```bash
bash scripts/start29.sh pack; cat "${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}/runs/round29/latest.json"
```

只上传清单 folder 指向的新目录中的 R29-report-*.zip 和全部 R29-scenes-*.zip。不要混用两次打包的分卷。包内含配置摘要、逐场景表及日志尾部，不含原始轨迹和训练权重。若在 doctor 或冒烟阶段就退出，另附对应报错日志。

## 5. 本地合成数据回归

在仓库根目录运行。无需 GPU。测试覆盖 CLI 加载模拟分片、反向传播、全模型前向、控制干预、概率守恒、删失、到期、重新绑定、原版 pairNow 对齐、检查点重载、故障日志和部分打包。

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1
python tests/test_semantics29.py && python tests/test_round29.py
python tests/test_cli29.py && python tests/test_launcher29.py
```
