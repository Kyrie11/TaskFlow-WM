# TaskFlow-WM V30 实验说明

基于上传的 V29 完整源码，保留旧训练器和代码指纹。V30 只增加 tf30、调度器、测试和本说明，并登记新包。请保持 taskflow、tf20 至 tf29 的 Python 文件内容和行尾不变。

## 一、部署与输入

在本地仓库根目录执行。补丁与完整源码二选一。已有本地改动时先检查补丁冲突。

```bash
git status --short
git apply --check ../TaskFlow-WM-V30.patch && git apply ../TaskFlow-WM-V30.patch
git add RUN_V30.md pyproject.toml scripts/flow30.py scripts/start30.sh tf30/*.py tests/test_*30.py
git diff --cached --check
git commit -m "Test resource handoff and pressure dependence on V29 backbones"
git push
```

服务器沿用 V29 Python 环境。设定一次环境变量并在同一个终端运行后续命令。

```bash
cd /home/senzeyu2/code/TaskFlow-WM
git pull --ff-only
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export GPUS=0,1 JOBS=4 WORKERS=1 BATCH=32 EVAL_BATCH=8
bash scripts/start30.sh plan && bash scripts/start30.sh doctor
```

doctor 校验 GPU、旧版代码、数据和索引、V29 参数文件。依赖 data/womd_v11_matched、runs/index15、runs/round22/matched/jobs/main/refresh-maint_{17,29,43}/config.json 和 runs/round29/val/{latent,hybrid}_{17,29,43}/{head.pt,done.json}。仅上传的统计分卷中没有 head.pt。如果曾清理运行目录，优先恢复这六个 V29 作业的原目录及旧索引。V30 不修改原目录，不需要图标签或冲突审计。

## 二、调度

先执行下面一行，依次完成冒烟、验证和锁定模型后的测试复评。

```bash
bash scripts/start30.sh all && bash scripts/start30.sh replicate
```

阶段之间串联，一个阶段内自动并发。两张卡各四个子进程，合计最多八个任务，自动分配。不要同时运行两个调度器。all 在验证后自动打包，replicate 在测试后自动打包。可分开执行这两个命令，先查训练曲线再看测试。共有 27 个验证作业和 54 个复评作业，完整表数 54+51+51=156。冒烟采用独立目录。

可选小规模路线先运行下列命令，随后接标准命令。pilot 只做种子 17 的一部分模型，已有正式结果可复用。

```bash
bash scripts/start30.sh smoke && bash scripts/start30.sh pilot
```

中断修复后续跑。自动跳过符合版本、文件哈希和配置的完整作业，中断作业从头恢复，旧目录重命名为 .old. 加时间戳。

```bash
bash scripts/start30.sh resume && bash scripts/start30.sh replicate
```

JOBS 是每卡并发。先看每小时完成的场景数、主机内存、I/O 和 GPU 利用率。若吞吐下降，改 JOBS=2 或 WORKERS=0。若 CUDA 显存不足先减并发。JOBS 变更可续跑。BATCH 只影响适配器，默认 32。EVAL_BATCH 默认 8。修改这两项会使相应实验签名变化，应从 all 重新运行。unpriced 保持旧版训练批量上限 16 和 12 轮，保证与旧 hybrid 对照。测试批量变化会改变 Monte Carlo 随机数与样本配对，所以所有对照按 V30 统一复评。

## 三、结果解读

| 模型 | 训练方式及要检验的问题 |
|---|---|
| latent、hybrid | 直接加载 V29 选定权重，统一重评 |
| unpriced | 从相同种子重训 hybrid，去除指针分数中的 −0.7V，保留代价输入及其他通道 |
| free | 冻结 latent，使用同样的角色、压力和首次事件监督，六路控制权重由无语义 MLP 学习 |
| factor | 同样的预测头，将身份与压力边缘概率相乘后控制 |
| joint | 同样的预测头，按联合概率控制 |
| memory、forget | 比较跨身份保留连续压力记忆和换对象时清空上一时刻记忆 |
| sample | 每五步抽一次压力状态，期间按该压力重算身份条件分布。无采样的确定性路径使用均值门 |

六个适配器均从同种子 latent 启动，冻结原模型并训练新增网络 6 轮。策略仍通过 20 步运动学递推获取梯度。新增资源有当前对象、短时旧对象、当前后车、未来身份分布和基于前后车的联合可行窗口。接收者可以从开放状态开始。未来监督由训练或评分函数单独计算。样本里未来才首次出现的无可见历史对象不在候选集内。

- 首先看 summary.csv.gz 和 paired.csv.gz。配对差值为左减右。误差越低越好，命中率和 gain 越高越好。关注单种子方向与场景区间。
- state5 是 0.5 秒后可评估的状态，handoff5 表示出现不同的正前车，包含从空到有。lost5、entry5、dual5 均使用事后结果，不能当作部署时的门。prefix_front 和 prefix_open 按起点分层，仍受评估完整性筛选。
- joint_mc 是从采样轨迹提取的六种状态加未知类的 Brier，已扣除 Monte Carlo 方差。id_mc 和 id_top1 单独检验生成世界的对象身份。ptr_top1、ptr_top3 和 ptr_brier 评估前缀指针。open_still_loaded 是转空确认时原车仍有压力的比例。对齐本身不能推断压力。
- gains.csv.gz 中 dep_gain 为保留同一前缀预测边缘分布、移除关联后的 Brier 减联合头 Brier。另看 joint:factorize 与 joint 的轨迹差。两种证据分别检验能否预测关联、控制是否利用关联。联合头和生成轨迹信息集不同，joint_gap 仅作诊断。
- noCV 仅关闭首次事件头中的匀速车道投影特征，不改变控制。noOld 去除保留的旧车槽，noTarget 去除预测新对象的加权特征，其他公开几何仍在。clear 表示换对象时清除压力记忆，mean 表示关闭压力抽样。noPointerV、noReset 为原始 hybrid 的同权重干预。
- probe_head、probe_load 比较成对第一步动作扰动后，模型下一时刻的压力预测及五步后的实际生成压力。仅在两分支参考相同且都可见时计算，零有效抽样时填零，必须结合 probe_coverage 阅读。probe_disagreement 会受八次采样波动影响。扰动后重放相同后续请求，这些值不估计因果作用。

## 四、冻结与停止

gates.csv.gz 输出逐域比较布尔值。guard 要求路径分数差的 95% 场景区间上界不超过对照的 0.5%，近距 Brier 的上界不超过对照加 0.001。path_win、state_win、cost_win、handoff_win 分别要求相对下降至少 0.5%、2%、2%、1%，上界小于零，且三种子至少两个改善。handoff_win 另要求至少 100 个场景。门槛为本轮研究预算的预设工程值。

保留 joint 作为主模型要在 ID、OOD 均通过相对 latent 的 guard，且两域同一个主指标 path_win 或 cost_win 成立。主张联合结构独立有效还要相对 factor 和 free 通过 guard，两个域同一机制指标 state_win 或 handoff_win 均成立，且检查 gains 和 factorize 的方向。若仅改善事件读出，保留辅助头。若机制与主模型均失败，冻结 latent，停止同类结构微调。公开阈值及未通过项。V30 测试域已反复使用，最终结论仍需新锁定面板。

## 五、打包和可选的独立规划评价

自动打包之外的手动命令如下。队列停止后使用。

```bash
bash scripts/start30.sh pack; cat "${TF_HOME:-/data0/senzeyu2/TaskFlow-WM}/runs/round30/latest.json"
```

检查 complete=81、partial=false、missing 为空、有 val、test_id 和 test_ood 三个阶段。上传最新 folder 内的 R30-report-*.zip 和所有 R30-scenes-*.zip。若只跑 all，27/27 代表仅验证完成。失败时允许打包残缺结果，返回非零码以便排查。

独立规划评价不属于上述训练命令的自动评分。若另有独立交互响应来源，可用 python -m tf30.plans candidates.csv regret.csv。每个场景、候选一行，列为 scene,action,supported,reference,latent,proposed。后三列为同口径代价，reference 必须来自独立响应评测。supported=1 表示共同可评估，至少两个有效候选才计算后悔值。程序无法核验数据来源是否独立。单一事实轨迹不能填作未执行动作的真值。

## 六、CPU 合成测试

```bash
export PYTHONPATH=. OMP_NUM_THREADS=1
python tests/test_round30.py && python tests/test_cli30.py
python tests/test_launcher30.py && python tests/test_plans30.py
```
