# V25 双 A30 操作单

## 1　串行准备

使用原 taskflow-wm 环境，将 TaskFlow-WM-v25.zip 放到 /home/senzeyu2/code。首次解压到新目录。已有同名目录时先核对版本，避免 -n 跳过旧文件。

```bash
cd /home/senzeyu2/code
unzip -n TaskFlow-WM-v25.zip
cd /home/senzeyu2/code/TaskFlow-WM-v25
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export GPUS=0,1 JOBS=3 WORKERS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset TF_REINDEX
nvidia-smi
df -h /data0 /dev/shm
python scripts/flow25.py plan
python scripts/flow25.py doctor
```

预期 17 类 × 3 种子 = 51 个正式任务，147 张场景评估表，另有 3 张单车干预表。所有结果写到 /data0/senzeyu2/TaskFlow-WM/runs/round25。旧目录只读。无需新建数据、人工标签、labels.ndjson 或重算索引。

### 服务器输入

下列路径均相对于 TF_HOME。每个历史实验需 17、29、43 三个种子的目录。

- data/womd_v11_matched 和 runs/index15。
- runs/round22/matched/jobs/main 下的 refresh-maint 与 dual-maint，保留 config.json、done.json。
- runs/round23/jobs 下的 jointAdapter 和 joint，保留 done.json、normal.csv.gz、原始梯度记录和 JointAdapter 的 last.pt。若 JointAdapter 权重已清理，可从 V22 refresh-maint 的 best.pt 与 V23 jointAdapter 的 done.json 中六个实际训练系数重建。训练脚本仍会核对三种子复评表。
- runs/round24/jobs 下的 goal、event、bothBack。三者均需 done.json、normal.csv.gz，goal 和 event 还需各自的 last.pt，bothBack 保留 grad.jsonl。
- 上传的历史统计 ZIP 没有大权重。请保留服务器上的 runs 原目录。doctor 会列出需要的权重及缺失参照。

## 2　自动并行启动

在 V25 项目根目录执行。

```bash
GPUS=0,1 JOBS=3 WORKERS=1 bash scripts/start25.sh all
```

脚本串行检查数据和依赖，随后对 17 个实验分别进行真实短批次冒烟。通过后正式队列按两卡、每卡三个独立进程并行。模型和种子之间无本轮权重依赖。每项内部训练、可能的尺度校准或单车干预、同权重各路评估按顺序执行。所有任务退出后再配对统计并分包。同一时刻只开一个调度器。

- openQuarter 训练 12 轮，和历史同协议。
- goalRead 与 eventRead 仅复评，前者另有单车干预。
- strong 恢复 V23 强基线，在冻结均值下仅用训练集一轮校准两种尺度。
- 其他 13 类冻结 JointAdapter，只训练新增层 4 轮。主线训练保留状态传播的反向梯度，显存和耗时尚未实测。上轮单项峰值分配约 449–716 MiB，不能直接推算本轮并发上限。

可以在 tmux 前台执行。需要后台运行时，用下面这组替代上面的启动命令。

```bash
mkdir -p "$TF_HOME/runs/round25"
nohup bash scripts/start25.sh all > "$TF_HOME/runs/round25/console.log" 2>&1 &
tail -f "$TF_HOME/runs/round25/start.log"
```

希望查看冒烟后再启动正式训练，可改用下面两条串联命令。

```bash
bash scripts/start25.sh smoke && bash scripts/start25.sh resume
```

## 3　排查和恢复

```bash
cd /home/senzeyu2/code/TaskFlow-WM-v25
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
tail -n 50 "$TF_HOME/runs/round25/start.log"
find "$TF_HOME/runs/round25/jobs" -mindepth 2 -maxdepth 2 -name done.json ! -path '*.old.*' | wc -l
grep -nE 'Traceback|RuntimeError|AssertionError|Error:|OutOfMemory' "$TF_HOME"/runs/round25/{smoke,jobs}/*/log.txt | tail -n 35
```

冒烟失败先查看对应日志。若因共享内存、GPU 或 DataLoader 资源不足，可稍降并发，冒烟未过时用 all。正式训练中断后可执行

```bash
GPUS=0,1 JOBS=2 WORKERS=0 bash scripts/start25.sh resume
```

resume 跳过指纹一致且输出完整的任务。中断的单项按新目录重新跑，旧目录加时间戳保留。指定版本的原数据与权重校验失败时不要改哈希或混用旧表。配对汇总只比较完整三种子面板。缺失项会标记 partial，不当作零。

## 4　最终打包和上传

正常 all 或 resume 退出即打包。若要单独打包，等待调度器退出，在 V25 根目录执行这一条。

```bash
TF_HOME=/data0/senzeyu2/TaskFlow-WM python scripts/flow25.py pack
```

每次生成独立快照。结果清单在 /data0/senzeyu2/TaskFlow-WM/runs/round25/latest.json。检查完整性并列出本次应上传的绝对路径。

```bash
python - <<'PY'
from pathlib import Path
import hashlib,json,zipfile
p=Path('/data0/senzeyu2/TaskFlow-WM/runs/round25/latest.json')
v=json.loads(p.read_text())
print({k:v[k] for k in ('complete','expected','partial','missing','missing_refs')})
for a in v['reports']+v['details']:
    f=Path(v['folder'])/a['name']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==a['sha256']
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None
    print(f)
PY
```

完整状态为 complete=51、partial=false、missing 及 missing_refs 为空。将同一次生成的所有 R25-report-*.zip 和 R25-scenes-*.zip 原样上传，各包独立且小于 16 MiB，不要合并。分批时先上传全部 report，再传 scenes。失败时 pack 可以非零退出并保留已完成的表和日志尾部，先上传报告包即可定位。

## 5　下一轮读表

- report/paired.csv 是场景等权比较，summary.csv 是种子与分组汇总，guard.csv 为相对 ADE 保护，grad.csv 为梯度抽查，focal.csv 为同一时刻单车干预配对。大表可能有 .gz 后缀。
- 二项对比为 A−B，四项为 A−B−C+D。距离单位为 m，报告里乘 1000 转成 mm。重复同一场景的多车不独立计数。训练检查点取固定末轮。
- 首先核对 strong、goalRead、eventRead 的原结果一致性。然后看 track 对 offset 和 strong，margin 对 gap，boundary 对 margin。检查 goalRead 的 constantT、noDamp、halfNew 和 focal。同一模型的干预和重训对照分别解释。
- 对响应优先看 moving_front 的 surface 对 project、indicator、strong，observedCost 对 observed，最后看 combo 相对各单项、基线和删去分支的变化。response_logit 是修正信号，da_response 是解码后作用。da_impact 只表示在保持历史滤波状态下删除最后两维的当拍直接作用，仅对连续成本试验臂解释为成本增量。fixedGate 是同权重替换基底的敏感性检查，indicator 是重新训练的对照。
- 非空换绑与转空分别看控制和纵向偏差。focal 取确认时刻开始至多五拍干预，前五拍和后五拍只在有完整窗口时纳入。事后日志身份只用于这项复核。
