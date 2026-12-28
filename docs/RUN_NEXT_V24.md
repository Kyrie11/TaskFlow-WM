# V24 双 A30 操作单

本轮使用服务器原有环境与真实 WOMD matched 数据。保留 V22、V23 原目录。无需 labels.ndjson，无新增手工标签、重建索引或仿真数据。

## 1　串行准备

将 TaskFlow-WM-v24.zip 放在 /home/senzeyu2/code，使用新的代码目录。已有同名目录时先确认版本，避免 unzip -n 跳过旧文件。

```bash
cd /home/senzeyu2/code
unzip -n TaskFlow-WM-v24.zip
cd /home/senzeyu2/code/TaskFlow-WM-v24
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export GPUS=0,1 JOBS=3 WORKERS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset TF_REINDEX
nvidia-smi
df -h /data0 /dev/shm
python scripts/flow24.py plan
python scripts/flow24.py doctor
```

doctor 核对原始数据、索引、场景顺序、CUDA、V22 主权重及 V23 比较表。以下路径都相对 TF_HOME。

- data/womd_v11_matched 与 runs/index15 沿用旧数据。
- runs/round22/matched/jobs/main/dual-maint_{17,29,43} 内保留 config.json、done.json、best.pt。
- runs/round23/jobs 下保留 joint、cut、refresh、jointAdapter、dual、copy 的三个种子目录和结果，dual 需 normal、new、both 三张表。modular 的 grad.jsonl 可额外读入。focal_29 仅用于补档，不影响训练。不要把本次缺项的分包覆盖服务器原件。
- 输出在 runs/round24。上一轮结果包只有统计表，单独下载不能替代服务器原始数组和权重。

## 2　推荐一次启动

```bash
GPUS=0,1 JOBS=3 WORKERS=1 bash scripts/start24.sh all
```

内部先检查依赖，随后 11 个实验各用种子 17 做真实短批次冒烟。全部通过才排正式 11 × 3 = 33 项。不同任务、种子可并行，不要再开第二个调度器。每卡同时 3 个进程，共 6 个，JOBS 表示每张卡。每个任务内部训练、冻结后校准、同权重各消融与复评串行。最终配对统计和打包串行。两组分类梯度训练 12 轮，九组纵向执行器训练 8 轮，bridge 另有训练折尺度校准。不会重训旧基线。

可选在 tmux 中执行，或用以下后台方式替代前台命令。

```bash
mkdir -p "$TF_HOME/runs/round24"
nohup bash scripts/start24.sh all > "$TF_HOME/runs/round24/console.log" 2>&1 &
tail -f "$TF_HOME/runs/round24/start.log"
```

若希望先看冒烟速度，以下两条串行替代 all。单独的 resume 跳过冒烟，只跳过指纹匹配且完整的正式任务。中断的单项重新开始，原目录加时间戳保存。

```bash
bash scripts/start24.sh smoke && bash scripts/start24.sh resume
```

先观察单任务秒数、整机每分钟完成的批次数、显存与共享内存。V23 的 joint_17 峰值分配约 693 MiB，V24 未测，不用显存容量比例推算并发。新执行器逐对计算，瓶颈还包括 GPU 算力、文件描述符、数据读取和 CPU。若拥塞，改 JOBS=2 WORKERS=0。若两个 GPU 都空闲且 I/O 充足，再尝试 JOBS=4。无需单独启动数据构建或旧版脚本。

## 3　排查与恢复

```bash
cd /home/senzeyu2/code/TaskFlow-WM-v24
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
tail -n 50 "$TF_HOME/runs/round24/start.log"
find "$TF_HOME/runs/round24/jobs" -mindepth 2 -maxdepth 2 -name done.json ! -path '*.old.*' | wc -l
grep -nE 'Traceback|RuntimeError|AssertionError|Error:|OutOfMemory' "$TF_HOME"/runs/round24/{smoke,jobs}/*/log.txt | tail -n 35
```

冒烟失败先修复报错后重跑 all。仅正式项失败可用下列命令。

```bash
GPUS=0,1 JOBS=2 WORKERS=0 bash scripts/start24.sh resume
```

V23 参照缺失时 doctor 会列出清单，独立新任务仍可运行，结果标为 partial。请勿修改校验值。单独 pack 可在任务退出后运行，报错也能收集日志。打包命令使用文件锁，运行期间不要与调度器并发执行。

## 4　查看并上传

all 和 resume 已自动打包。需要重新打包时，在 V24 项目根目录执行这一条。

```bash
TF_HOME=/data0/senzeyu2/TaskFlow-WM python scripts/flow24.py pack
```

每次生成新目录，读取最新目录和校验信息。下面的命令逐包验证完整性并列出上传路径。

```bash
python - <<'PY'
from pathlib import Path
import hashlib,json,zipfile
p=Path('/data0/senzeyu2/TaskFlow-WM/runs/round24/latest.json')
v=json.loads(p.read_text())
print({k:v[k] for k in ('complete','expected','partial','missing','missing_refs','recovered_focal29')})
for a in v['reports']+v['details']:
    f=Path(v['folder'])/a['name']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==a['sha256']
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None
    print(f)
PY
```

完整条件为 complete=33、partial=false、missing 和 missing_refs 为空。请上传同一最新目录下全部 R24-report-*.zip 与 R24-scenes-*.zip，按编号原样上传。每个是独立 ZIP，小于 16 MiB，没有跨包切断 CSV。不必再次压成单包。若需分批，先给所有 report 包，再给 scenes 包。report 内的 bundle.json 记录需收到的场景包及 SHA-256。若服务器保留了本轮缺失的 V23 focal_29，会自动附入报告。partial 时 pack 返回非零并保留可用结果，发送 report 可先排查。无需上传原始数据、检查点和所有历史 runs。

## 5　读表约定

报告内 round24/report/paired.csv 是场景配对，原始距离用 m。summary.csv 含每种子中间变量，grad.csv 是梯度抽查，guard.csv 为 2% ADE 保护。两项对比按 A−B，四项按 A−B−C+D。adapter 指 V23 jointAdapter，new 和 both 是 V23 Dual 的两种读出。da_ 是同一状态解码后的首拍物理加速度差，单位 m/s²，带 at_event 的 da_ 为事件拍绝对值或非零率。归因优先比较同一模型家族。关注 goal−instant、bridge−goal、event−bridge、expo24−speed24 和 expo24−active24，以及相应同权重开关。未通过检查时保留日志，不按单种子定结论。
