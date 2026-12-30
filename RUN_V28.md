# V28 ｜ 强上下文、执行参考、可观察关系的分离实验

V28 和 V27 的代码及输出目录隔离。需要已有 V27 的 WOMD matched 分片、index15 和上一轮使用的每种子 offset 父实验 config.json。沿用 V27 的 Python、PyTorch CUDA、NumPy、pandas 环境。主线从头训练，不需要下载旧权重。路径覆盖统计独立使用已生成的 round27_routes。所有试验均为研究诊断。

## 1　从已上传的 V28 修复启动

本次增量补丁的基线为已经含有 `tf28/` 的 V28。将补丁放在仓库上一级，在原 V28 仓库根目录执行以下命令。若使用修复版完整源码，请跳过这两行。保留原先的 TF_HOME 与独立数据目录。

```bash
git apply --check ../TaskFlow-WM-V28-fix.patch
git apply ../TaskFlow-WM-V28-fix.patch
```

原版 `tf28/train.py` 第 327 行在构造输出路径时触发 `NameError: name 'Path' is not defined`。V27 配置导入了 Path，V28 配置只选取了部分名字。旧入口依赖通配导入，13 个分支都会在调用 run 前退出。调度器把子进程输出重定向到了各自的 log.txt，终端只打印返回码异常。重试前可查看原始日志。

```bash
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
tail -n 40 "$TF_HOME/runs/round28/smoke/context_17/log.txt"
```

在已激活的 taskflow-wm 环境、修复后仓库根目录运行。项目依赖已补列 pandas。已有 V27 环境通常无需重装。

```bash
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export GPUS=0,1 JOBS=2 WORKERS=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
bash scripts/start28.sh plan
bash scripts/start28.sh doctor
```

doctor 会在派发前加载训练模块并构建命令行解析器，随后检查 matched 数据、索引、父配置与 CUDA。各任务失败时会显示分支、GPU、日志路径和最后 8 KiB 日志。并行输出按消息加锁，烟测也会检查结果清单、签名和文件摘要。输出不完整时 all 不进入正式训练。

如需在没有数据或 GPU 的机器上做回归测试，可在仓库根目录运行以下命令。命令行集成测试在临时目录创建合成分片、索引和配置。默认测试 context 与 pairDelta，加 --all 覆盖 13 臂，另用 pairDelta 合成权重复测 ID 与 OOD 入口。调度器测试会故意缺失父配置并损坏临时覆盖报告，预期最后打印 PASS。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python tests/test_cli28.py --all
python tests/test_launcher28.py
python tests/test_round28.py
python tests/test_interventions28.py
python tests/test_coverage28.py
```

CPU 选项只供单任务烟测，正式调度仍使用 CUDA。对模型、损失、预测时域、种子、分组与比较规则均未做改动。合成测试不能替代真实 WOMD 验证。

默认每卡两个进程，即四个并发任务。JOBS 按每卡计。先用 smoke 的 done.json 查看 peak_mb，同时用 nvidia-smi、CPU、磁盘吞吐与单轮耗时判断是否调到每卡 3 或 4。小模型权重大小不能代表训练峰值。若显存不足可用 JOBS=1 重启失败阶段。训练读取从 TF_HOME/data/womd_v11_matched 和 TF_HOME/runs/index15 开始，输出到 TF_HOME/runs/round28。

## 2　执行顺序

使用同一输出锁，下面的脚本命令依次执行。单个命令内部自动派发并发作业。无需另开两个终端指定不同卡。

```bash
bash scripts/start28.sh coverage
bash scripts/start28.sh all
```

coverage 是单独的 CPU 诊断。若已删路径缓存，请先运行 bash scripts/start27.sh routes 恢复缓存，需有原 WOMD 数据和 protobuf 环境。缺少此缓存仍可独立执行 all 与 replicate。没有人工 labels.ndjson 依赖。all 将先对各臂做短 smoke，随后运行 39 个完整训练和验证作业并自动打包。仅想先检查速度时运行 bash scripts/start28.sh smoke，随后用 resume 可直接进入正式验证。pilot 会跑 6 个种子 17 的完整训练作业，它们可被 resume 复用。

验证阶段完成后，先归档验证结论和预先选定的主对比、容忍限，再在同一终端执行以下两条。replicate 自动检查 39 个验证 checkpoint，另起 78 个只评价不训练的 ID/OOD 作业。pack 可在队列退出后单独重复执行，即使不完整也会产出带 missing 的诊断包并返回非零状态。

```bash
bash scripts/start28.sh replicate
bash scripts/start28.sh pack
```

若希望串行自动完成，冻结比较规则后可一次执行以下命令，coverage 仍需如上单独执行。脚本会在 all 与 replicate 后各自动打包一次。

```bash
bash scripts/start28.sh all && bash scripts/start28.sh replicate
```

中断恢复用 bash scripts/start28.sh resume。只有 replication.json 中的代码摘要和复测列表都与当前版本相符时，resume 才继续复测。旧版本的标记不会启动测试集作业。已完成且摘要匹配的作业跳过。旧目录会重命名留存。若尚在 smoke 阶段就出错，先检查对应 smoke 目录的 log.txt 并重做 smoke。不要把旧版本的 done.json 复制到新目录。

修复改变了 code(28)，旧版 V28 训练结果与 coverage 摘要将失效。V22 父配置和 V27 路径缓存不受影响。若之前已完成 coverage 且需要随包上传，请在修复后重跑 coverage。缺失或损坏的可选覆盖结果会被排除，主实验仍可打包。

最后按 latest.json 给出的最新文件夹上传，主要分析先传 R28-report-*.zip，完整复核再附同目录的所有 R28-scenes-*.zip。各 ZIP 独立解压。分包避免一次上传大文件，不含权重。coverage 的状态在包内 bundle.json 的 coverage 字段。

```bash
python - <<'PY'
import json,os
from pathlib import Path
data=json.loads((Path(os.environ.get('TF_HOME','/data0/senzeyu2/TaskFlow-WM'))/'runs/round28/latest.json').read_text())
print(data['folder'],data['complete'],data['expected'],data['missing'],data['coverage'])
for z in data['reports']+data['details']:
    print(Path(data['folder'])/z['name'])
PY
```

全套完成应为 117/117 个作业，验证 87、ID 69、OOD 69 份逐场景表。coverage 不计入这些数量。pack 只导出最新一次摘要校验通过的目录；如有 missing 或 report_error 请保留故障包。

## 3　实验含义与读表

- 13 臂，共用 12 轮、3 种子、每次预测 2 秒，8 组配对随机数与双轴 0.5 创新。context、latent、geometry、hybrid 复用 V27 对应前向。V27 的 long 是 12 轮 hybrid。模型按自身当前状态采样事件，各臂同轮数并不保证相同运行时间和活跃参数。
- slow 等同在 geometry 上永远只选开放核心。openV 对应 hybrid 强制开放，仍读开放任务的有限搜索信息。center 只将 slow 的名义速度基准换为当前速度，保留执行偏移和锚点特征。slowD0 关闭正阻尼并重新训练。noK、noD 只做同权重推理干预。
- 5 个 pair 臂均基于 context，统一对稳定三帧且有前车的非 Ego 车辆作用。pairCtx 使用上下文投影代替关系槽，pairNow 从第 2 步起刷新，pairMem 记录起始前车，pairSingle 仍使用 pairMem 的关系和事件监督但对三控制分支求均值，pairDelta 另打开前车为 Ego 时的一秒余量差。pairCtx 额外启用投影网络。比较中重点看输入和梯度路径，不能宣称参数严格等效。
- 关系头仅在起点从可见状态一次预测 19 个离散风险。前三帧确认规则决定前两步退出概率为 0。带风险掩码的竞争风险负对数似然训练权重 0.1。累计继续、转开放、换前车的概率作为下一步三路控制修正的混合权重，最后一步复用第 19 个边界预测。修正各通道上限 0.15 logit。这是控制期望混合，未从该头采样新任务，不与 hybrid 的内部多次事件混为一谈。所有未来标签只进入损失与评分。候选动作只能经后续可见轨迹影响模型。
- 先读 paired.csv.gz 的 contrast、phase、group、metric、mean、lo、hi 和 s17/s29/s43。四个名称的对比表示第一项减第二项减第三项加第四项。误差下降为负。单种子或缺失种子的作业只有描述统计。原始单位为米、秒或概率。summary.csv.gz 用于看绝对量和分种子表现。
- risk19 与 ego_risk 的 head_ibs/head_brier 是关系头本身评分，mc_ibs/mc_brier 是从随机轨迹提取的几何变化评分。二者目标掩码、未知处理与条件信息不同。path_energy 对二维位置整段向量用除以时间步数平方根的欧氏距离，反映单车时间相关性。riskXY 的 near_brier 对实际 Ego 与随机其他车的 2 m 分离轴近距事件做有限样本校正。expected_cost_mae 对比实际代价与样本平均代价。只作事实回放。
- tight_eligible 只计紧迫组中确实启用关系补偿的车。pressure_up/down 按录制起点的余量代价增减分组。pair_enabled、delta_used 统计通道覆盖，pair_abs、mix_abs、direct_delta_abs 分别是修正、相对继续分支、固定混合概率仅去除差量时的绝对 logit 变化。zeroDelta 另允许起点评分和整段轨迹一起变化。仅 pairDelta 有实际差量输入。hybrid 正常评估时 law_tv 是事件分布去掉 Exposure 后的同状态总变差。其余试验中填零不作解释。新生命周期诊断按 19 个后续边界计，旧 reset 含首帧零值按 20 步计。
- coverage.csv 的分母包含面板内没有候选的车辆对，要求两车在该时域有效。以二维轨迹线段相交且横交夹角至少 20° 为弱参考，选绝对通过时间差最小的交点，near 要求差不超过 2 秒。near_clear 排除起点已覆盖参考点的情况。near_hit 和 near_top1 用 3 m 距离代理，near_joint 还要求同槽两车足迹入点时间差不超过 2 秒。both_pair 与 both_slots 分开，ego_first 等标志可以在同对不同槽同时出现。pairs.csv.gz 仅列有候选或相交参考的行。没有高程、精确车道语义与人工优先权，不能把代理率当作真值。每个时域的有效分母可变。

本地 CPU 测试只验证代码行为和合成面板报告。真实训练与 GPU 资源配置有待实测。
