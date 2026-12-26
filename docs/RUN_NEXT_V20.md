# TaskFlow-WM V20 双 A30 操作单

建议先跑一键版。解压到新目录，复用现有 Conda 环境、WOMD 与旧权重。无需人工标签。默认不重建索引，也不重跑 10,000 条搜索。只读 round19，结果写入 /data0/senzeyu2/TaskFlow-WM/runs/round20。

## 1　串行准备

把 TaskFlow-WM-v20.zip 放在 /home/senzeyu2/code。首次在同一终端执行下列命令。后续新终端重新执行 cd 和 export。

```bash
cd /home/senzeyu2/code
unzip -n TaskFlow-WM-v20.zip
cd /home/senzeyu2/code/TaskFlow-WM-v20
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export WOMD_ROOT=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
export R="$TF_HOME/runs/round20"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TF_REINDEX
mkdir -p "$R"
python -c 'import torch,numpy,pandas; print(torch.__version__,torch.cuda.device_count()); assert torch.cuda.device_count()>=2'
nvidia-smi
df -h /data0 /dev/shm
python research/round10/selftest.py
python scripts/flow20.py doctor
python scripts/flow20.py plan core task response --name main
python scripts/flow20.py plan types --profile wide --name roles
```

自测第一项故意验证空队列，会显示 No completed jobs。末行应为 R20 competing outcomes, sampling and path attribution passed。检查 matched、wide 均 validated，计划 17 和 4 项。主实验使用 womd_v11_matched、index15，角色实验使用 womd15_wide、index15w。若 wide 暂缺，启动时设 WIDE=0 后面单独补跑。原始数据目录和 Waymo protobuf 仅独立几何支路需要。若希望先短测，可执行下面一行，完成后再启动正式队列。

```bash
python scripts/flow20.py run smoke --name smoke20 --gpus 0 1 --jobs 1
```

## 2　推荐一键运行

```bash
JOBS_PER_GPU=2 WIDE=1 OLD=1 REPEAT=0 NEG_RECORDS=2000 nohup bash scripts/start20.sh > "$R/start.log" 2>&1 &
echo $! > "$R/start.pid"
tail -f "$R/start.log"
```

Ctrl+C 仅退出 tail。默认 21 次训练。若希望一次性完成主队列三种子，启动时设 REPEAT=1，额外 34 次训练。建议先看 17 是否有机制激活和数据支持。旧权重缺失时会在 old/factor20.json 记录，主队列仍可运行。脚本遇到分支错误会尝试保留其他结果并以非零状态退出。

| 顺序 | 运行任务 | 依赖 |
|---|---|---|
| A | latent、release、negative 三项 CPU | 相互并行，并与 GPU 重叠 |
| B | 旧 V19 Mark/Cut 端点重积分及 Cut 单车换绑 | GPU 0，优先复用三个种子的 best.pt |
| C | main 17 项 | 等 B。先真实样本预检，后双卡各两个独立进程 |
| D | 单车干预与汇总 | 等 main。使用已训练权重，无额外训练 |
| E | wide/roles 4 项 | 与前面 GPU 串行，内部并发，训练样本按初始角色和哈希去重 |
| F | 可选 rep 34 项和 pool，随后 rep 单车诊断 | 等 E。pool 不训练，要求 main 加 rep 齐全 |
| G | pack | 等全部后台任务退出。自动补收旧 quarter 和 screen 的现存汇总，不改原目录 |

V19 screen 日志单臂训练轮次合计中位约 900 秒，其中加载等待约 1.1 秒，峰值 allocated 最大约 1,039 MiB，不含全部显存开销。默认每卡两并发，已限制 CPU 线程，优先测 2 与 3 的每小时完成量和峰值保留显存。可设 JOBS_PER_GPU=3，显存余量不等于吞吐余量。不要启动多个使用相同输出目录的队列。V20 三尺度复算有额外评测时间，未实测总耗时。

## 3　按需单独运行与恢复

已启动一键版时不要重复运行以下命令。相同计划重入跳过 done 项，未完成子目录归档后从头训练。若参数、代码或种子计划改变请换 --name。以下三项可同时运行，也可和 GPU 并行。

```bash
python -u scripts/flow20.py latent > "$R/states.log" 2>&1 & L=$!
python -u -m tf20.release --data "$TF_HOME/data/womd_v11_matched" --index "$TF_HOME/runs/index15" --out "$R/matched" > "$R/release.log" 2>&1 & U=$!
python -u -m tf20.negative --root "$WOMD_ROOT" --out "$R/geometry" --records 2000 > "$R/negative.log" 2>&1 & G=$!
```

以下 GPU 各行按顺序执行，按需选择。每个 run 自带训练前检查。先确认 main 后再 pool。剩余变体在本轮不作为自动验收。

```bash
CUDA_VISIBLE_DEVICES=0 python -m tf20.factor --old && python -m tf20.aggregate "$R/old"
python scripts/flow20.py run core task response --name main --seeds 17 --gpus 0 1 --jobs 2
CUDA_VISIBLE_DEVICES=0 python -m tf20.factor --name main --seeds 17 && python -m tf20.aggregate "$R/focus_main"
python scripts/flow20.py run types --profile wide --name roles --seeds 17 --gpus 0 1 --jobs 2
python scripts/flow20.py run core task response --name rep --seeds 29 43 --gpus 0 1 --jobs 2
python scripts/flow20.py pool
CUDA_VISIBLE_DEVICES=0 python -m tf20.factor --name rep --seeds 29 43 && python -m tf20.aggregate "$R/focus_rep"
```

若需要严格分离 best 和 last 的选择效应，额外运行同轮对照。旧实验没有完整末轮权重。这个队列独立，不纳入默认的 pool。

```bash
python scripts/flow20.py run repeat --name epoch --seeds 17 29 43 --gpus 0 1 --jobs 2
CUDA_VISIBLE_DEVICES=0 python -m tf20.factor --name epoch --seeds 17 29 43 && python -m tf20.aggregate "$R/focus_epoch"
```

手工启动了三个 CPU 作业时，在同一终端等待，然后查日志。

```bash
wait "$L" || tail -50 "$R/states.log"
wait "$U" || tail -50 "$R/release.log"
wait "$G" || tail -50 "$R/negative.log"
```

## 4　检查输出

```bash
find "$R" -name status.json -print -exec cat {} \;
find "$R" -name factor20.json -print -exec cat {} \;
ls "$R"/matched/{fixed20,cohort19,residual19,release20}.csv
ls "$R"/geometry/negative20.*
ls "$TF_HOME"/runs/round19/matched/jobs/quarter/{summary,paired}.csv
```

默认 main 17、roles 4。重复版另有 rep 34 和 pooled 51。status 的 partial 为 false 才表示该队列齐全。缺旧表先查原目录，若旧单项结果及 plan 还在，可用原 V19 工程的 python scripts/flow19.py report 重建旧汇总。若旧目录全无，直接打包当前结果，缺失明确记录。若需要复跑 25% 学习效率实验，在 V20 主队列完成后另用以下命令，它用于比较新的设计，不复原旧版 quarter。

```bash
python scripts/flow20.py run core task response --name quarter20 --budget 25 --seeds 17 --gpus 0 1 --jobs 2
```

优先读取 old 与 focus_main 下 factor_summary.csv，主队列 paired.csv、guard.csv、summary.csv 的激活量和 energy、energy75、energy50。wide 单独看 zone20、at_shared、random20。factor 的 best 和 last 相同则单车只保留 best，路径分解 epoch 队列仍输出二者。几何图中深色为双方均接近某个候选的 XY 投影，浅色为非空候选。无真实独立规划成本时不要手工生成标签或结果。

## 5　最后一条打包命令

等待所有作业退出。回传 /data0/senzeyu2/TaskFlow-WM/runs/TaskFlow-WM-R20-upload.zip 原包即可，不要再解压筛文件。包中含匿名场景差、单车诊断、配置、状态、旧表和日志末尾，不含原始轨迹、训练权重或地图分片。

```bash
TF_HOME=/data0/senzeyu2/TaskFlow-WM python scripts/flow20.py pack
```
