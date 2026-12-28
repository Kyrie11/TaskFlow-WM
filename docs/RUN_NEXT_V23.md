# V23 ｜ 双 A30 操作单

本轮固定使用旧版的真实 WOMD matched 数据、index15、V22 主队列。无须 labels.ndjson，无须下载新数据，不需重新生成索引。保留旧目录。摘要包不包含服务器权重。

## 1　先串行准备

在原有 taskflow-wm 环境下，把 TaskFlow-WM-v23.zip 放进 /home/senzeyu2/code。首次解压到新目录。

```bash
cd /home/senzeyu2/code
unzip -n TaskFlow-WM-v23.zip
cd /home/senzeyu2/code/TaskFlow-WM-v23
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export GPUS=0,1 JOBS=3 WORKERS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset TF_REINDEX
nvidia-smi
df -h /data0 /dev/shm
python scripts/flow23.py plan
python scripts/flow23.py doctor
```

预计 21 种任务 × 3 种子 = 63 项。doctor 校验数据来源、清单、索引摘要、场景顺序、CUDA 和旧文件。主队列读取以下位置。

- /data0/senzeyu2/TaskFlow-WM/data/womd_v11_matched
- /data0/senzeyu2/TaskFlow-WM/runs/index15
- /data0/senzeyu2/TaskFlow-WM/runs/round22/matched/jobs/main 下的 base-off、base-copy、base-yaw、direct-off、dual-maint、refresh-maint 各自的 _17、_29、_43。保留 config.json、done.json、best.pt。即使 V22 只做了复评，原流程也会复制权重到这层。smallDirect 只读其配置与完成记录，doctor 额外核查 best.pt。
- 输出固定为 /data0/senzeyu2/TaskFlow-WM/runs/round23。V20–V22 与原数据只读。

## 2　一次启动，内部调度

```bash
bash scripts/start23.sh all
```

可以在 tmux 中前台运行。也可以选下列后台方式，二者选一种。

```bash
mkdir -p "$TF_HOME/runs/round23"
nohup bash scripts/start23.sh all > "$TF_HOME/runs/round23/console.log" 2>&1 &
tail -f "$TF_HOME/runs/round23/start.log"
```

顺序为公共检查 → 各任务 seed 17 的真实批次冒烟 → 正式队列 → CPU 配对统计 → 打包。冒烟与正式结果分开，正式部分所有任务互不依赖，调度器自动补空位。每个训练进程内训练、末轮保存、同权重复评串行，不能同时启动多个调度器。默认每卡 3 进程，共 6 个。400 MB 是旧任务的观察值，实际还要计入上下文、采样和 I/O。若余量充足且吞吐确实提高，可在下一次启动改 JOBS=4。显存或共享内存紧张可降为 JOBS=1 WORKERS=0。每个任务日志记录时间、裁剪比例和峰值显存。无需并行启动旧版脚本。

单独跑冒烟可用下列两条命令，第二条只在第一条通过后执行。已经执行 all 时跳过。

```bash
bash scripts/start23.sh smoke && bash scripts/start23.sh resume
```

冒烟检查与父模型零校正一致、历史截断一致、概率质量守恒、NewOnly 复现与首拍单对象分支一致，并对训练任务测试反传。此处的历史截断保持原日志 Ego 端点固定，不代表所有数据预处理都已独立审计。

## 3　检查和恢复

```bash
cd /home/senzeyu2/code/TaskFlow-WM-v23
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
R="$TF_HOME/runs/round23"
tail -n 35 "$R/start.log"
find "$R/jobs" -mindepth 2 -maxdepth 2 -name done.json -not -path '*.old.*' | wc -l
grep -nE 'Traceback|Error:|out of memory' "$R"/jobs/*/log.txt "$R"/smoke/*/log.txt | tail -n 25
cat "$R/latest.json"
```

latest.json 在打包时生成。all 在冒烟失败时阻止正式启动，保存可供定位的日志包。修复后可重跑 all。若正式阶段中断，等旧进程退出后执行以下命令。resume 跳过单独的冒烟阶段，仍执行每项前向检查。源代码或父权重指纹变化时，旧目录改名保留，未完成任务从头重跑。已成功且签名相同的任务跳过。

```bash
GPUS=0,1 JOBS=2 WORKERS=0 bash scripts/start23.sh resume
```

若只有某个旧权重缺失，先确认原服务器相应目录是否仍在。只要公共数据校验通过，可用 resume 跑独立任务，缺依赖项会单独失败并记录。缺种子时只汇总齐全的成对比较，结果包标注 partial。即使零任务完成也可打包错误日志。程序在部分完成时返回非零，不能把它当作完整验收。

## 4　结果中先看哪些项目

|组|任务与控制变量|先看|
|---|---|---|
|梯度|joint、cut、modular，12 轮固定末轮、相同种子和数据流|grad.csv 的 motion_norm、hazard_norm、open_norm、cosine_motion_hazard，另查 train.jsonl 的裁剪率，联合看时间、标记、ADE、Energy|
|表示|smallDirect、smallCopy、smallBase 在相同 25% 训练场景重训 12 轮。base、copy、yaw 从 V22 检查点做同权重通道开关|smallBase 对 smallCopy，base:dropTask、dropGeo、dropBoth。仅推理遮挡可能分布外|
|换绑|dual 同权重 normal、new、newNull、newOther、去约束、去相对量、pin、branch 和 both。refresh 提供强基线|exit_new、new10、稳定与转空。newOther 无替代时保持，pressure23 在该臂记录存在替代的使用比例|
|单车与转空|focal 每种子 355 个焦点 × 6 次，release 只训练转空的纵向补偿|focal true-empty interaction、empty-pin interaction。首拍 accel、curvature 是有符号差值，无越小越好含义|
|瞬态与惯性|冻结 refresh，训练 level、pulse、jointAdapter、carry、resetCarry 各 3 轮|联合对单项、同权重去分量、延续对清零，避免把冻结额外训练归因于任务语义|
|响应|冻结 refresh，speed、support、impact 各 3 轮。后者另测去掉曝光、反号、延迟、关闭|moving_front、tight20、open20 的幅度、起始、误报和漏报。support 是速度乘曝光非零指示的额外交互，和统计动作支持度区分|

paired.csv 的两项对比为第一项减第二项，四项对比为 A−B−C+D，带冒号后缀表示复用同一组权重。点估计先按场景配对再平均三个种子，区间 2,000 次重抽。距离、Energy 原始单位为 m。summary.csv 的 actors 是组内每场景平均车辆数。share_worse 与 drive_worse 是逐车逐拍对组内的平均指示和平均带掩码修正，二者比值给出恶化曝光下平均控制 logit 修正。better、unchanged 同理。riskXY 组才使用 cost23、gap23。guard.csv 报告相对 ADE 上界是否低于 2%。每个运行目录里的压缩场景表可重算统计。完整报告在 latest.json 指向的 report_时间戳 目录内，压缩包中统一为 round23/report。

## 5　最后串行打包上传

all 或 resume 正常结束后已自动打包，单独重新打包用下列命令。包内包含逐场景表、诊断、汇总、失败日志和完整性清单，不含原始轨迹及权重。

```bash
cd /home/senzeyu2/code/TaskFlow-WM-v23
TF_HOME=/data0/senzeyu2/TaskFlow-WM python scripts/flow23.py pack
```

上传 /data0/senzeyu2/TaskFlow-WM/runs/TaskFlow-WM-R23-upload.zip。保留服务器端的 last.pt 和所有旧权重。若包中 partial 为 true，仍可先上传定位失败任务。

## 可选的 CPU 复核

解压 R22 结果后，将以下变量指向包含 matched、focal 等子目录的 round22 目录。与 GPU 训练相互独立，可并行运行。制图需要 Matplotlib 和中文字体。

```bash
export R22DIR="$TF_HOME/runs/round22"
PYTHONPATH=. python research/round13/test_cpu.py "$R22DIR"
python -m tf23.recheck "$R22DIR" research/round13
python research/round13/figure.py "$R22DIR"
```
