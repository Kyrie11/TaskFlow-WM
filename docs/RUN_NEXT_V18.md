# TaskFlow-WM V18 服务器操作单

只需上传 TaskFlow-WM-v18.zip 到 /home/senzeyu2/code。解压后独立运行，无需覆盖旧代码，无需移动已放在 /data0 的结果。复用真实 WOMD、data/womd_v11_matched、runs/index15。此轮不要求外部 labels.ndjson、人工审核、旧训练权重或 matplotlib。

## 1　先串行准备

在原 taskflow-wm 环境执行。首次解压一次，后续重入直接从进入 v18 目录开始。

```bash
cd /home/senzeyu2/code
unzip -n TaskFlow-WM-v18.zip
cd /home/senzeyu2/code/TaskFlow-WM-v18
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export WOMD_ROOT=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
export R="$TF_HOME/runs/round18"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset TF_REINDEX
mkdir -p "$R"
python -c 'import torch,pandas,numpy; from waymo_open_dataset.protos import scenario_pb2; print(torch.__version__,torch.cuda.device_count()); assert torch.cuda.device_count()>=2'
nvidia-smi
df -h /data0 /dev/shm
ulimit -n
python research/round8/selftest.py
python scripts/flow18.py doctor
python scripts/flow18.py plan core goal response --name screen
```

自测会故意显示一次 No completed jobs 验证空队列，最后应显示 checks passed。doctor 的 matched 应为 validated，计划 26 项。R17 使用的是 index15，勿重建或修改散列。若路径不同，用实际包含标准 training 分片的目录设置 WOMD_ROOT。wide 只用于可选旧新计时。若本机确实重建为 index16，使用 TF_REINDEX=1 会另写 matched_reindex，先确认 cohort 与原数据一致。建议在 Linux 上保留足够的文件句柄与共享内存。

## 2　推荐一键路线

```bash
JOBS_PER_GPU=2 CPU_JOBS=3 RECORDS=10000 nohup bash scripts/start18.sh > "$R/start.log" 2>&1 &
echo $! > "$R/start.pid"
tail -f "$R/start.log"
```

Ctrl+C 仅退出 tail。已自动执行下列顺序，无需再运行第 3 节的同名任务。

1. doctor 后，并行启动 CPU 几何复核 2,000 条、CPU 潜变量诊断、CPU 扩搜 10,000 条以及 GPU 队列。CPU_JOBS 是扩搜进程数，另两项各自运行。
2. GPU 先在真实批次串行检查输入、因果时钟、换绑概率、CE 梯度隔离、反向和评分。然后两张 A30 各 2 个进程动态领取任务。所有 26 项均为 matched、seed 17、只报 val、20 步、12 轮、8 个样本。不同训练臂可并行，每个权重的多次重放依次执行。
3. 等所有进程退出，汇总并打包。发生失败时尽量保留已完成结果，检查日志。若进程被系统终止，等相关任务全部退出后手动打包。

默认每卡 2 个进程共 4 个训练。显存占用不能表示算力余量。若 GPU 持续空闲且 CPU、I/O、共享内存均充足，可下次用 JOBS_PER_GPU=3。若卡满或抖动大，保持 2 或降为 1。JOBS_PER_GPU 不改变实验配置。CPU 忙时先减 CPU_JOBS。避免同时启动不同的双卡队列。按 R17 计时粗略折算，每个作业约 12–21 分钟，新增重放、预检、并发及扩搜可能改变时间，不能保证整轮耗时。

## 3　手动路线，仅替代第 2 节

需要先检查时，可单独运行下面的四臂短训练。先等它结束，再启正式队列。它另存 smoke18，不能替代主结果。若需要重复测 wide 新旧计时，选 GPU 空闲时单独运行 bench，不能与任何训练并发。

```bash
python scripts/flow18.py run smoke --name smoke18 --gpus 0 1 --jobs 1
# 可选
python scripts/flow18.py bench --profile wide --gpus 0
```

下面四项可并行，沿用第 1 节的环境变量。可在同一终端一次执行。若 CPU 紧张，可先单独跑完 GPU，再做其余三项。完成后执行第 5 节打包。

```bash
python -u scripts/flow18.py graph --records 2000 > "$R/graph.log" 2>&1 & G=$!
python -u scripts/flow18.py latent > "$R/latent.log" 2>&1 & L=$!
python -u scripts/flow18.py sweep --records 10000 --workers 3 > "$R/sweep.log" 2>&1 & S=$!
python -u scripts/flow18.py run core goal response --name screen --horizon 20 --seeds 17 --gpus 0 1 --jobs 2 --workers 1 --eval-batch 16
wait "$G" || tail -50 "$R/graph.log"
wait "$L" || tail -50 "$R/latent.log"
wait "$S" || tail -50 "$R/sweep.log"
```

若希望最先解决换绑，单跑 run core --name core18 即可，仍使用 flow18.py。之后再按同名配置完成该队列。不要把分批不同名称的报告当成共同权重。默认整合队列已去除 Base、Pin 的重复训练。

## 4　检查和恢复

```bash
cd /home/senzeyu2/code/TaskFlow-WM-v18
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export R="$TF_HOME/runs/round18"
tail -30 "$R"/{start,graph,latent,sweep}.log
find "$R/matched/jobs/screen" -name done.json | wc -l
cat "$R/matched/jobs/screen/status.json"
```

最后两项在创建训练目录与汇总后可用。正常为 26 complete 且 partial 为 false。各臂日志在 matched/jobs/screen 下的同名 .log。CPU 任务另查下表。只缺某一项时仅重跑该命令。训练中断后保持相同目录、代码、数据、随机种子和批量参数再执行 run，自动跳过完成项，把未完成目录移至 incomplete 后重跑。若改了代码、样本数或配置，使用新 --name，避免混合旧结果。不要删除上一轮训练。只在队列结束后用 python scripts/flow18.py report 重建汇总。

| round18 下文件 | 检查内容 |
|---|---|
| graph2000/geometry.json、audit.csv、geometry.svg | 计数、原因、裁剪、容差和图。缺少可选 PNG 不影响主结果 |
| sweep10000/sweep.json、sweep.csv、sweep.svg | 扩大搜索的新增与挤出命中、分母、场景、截断、置信区间 |
| matched/latent.json | 硬重置、不同保留比例、跨切换残差，只用验证集评分 |
| matched/jobs/screen/summary.csv、paired.csv、guard.csv、cluster.csv.gz | 组均值、配对差、相对 ADE 区间和选定的匿名逐场景差值。@ 表示同权重重放 |
| matched/jobs/screen/plan.json、status.json | 计划、缺项与完成情况 |

首次分析不必运行后两项。若 10,000 条近同时组仍少，在小规模 sweep 结束后可运行第一条，0 表示全量标准 training。按原始场景去重，分片共享缓存，预算间有重叠。可能耗时较长，结果写 sweep0。不要同时运行共享缓存的两个 sweep。第二条为预置的 10 臂 × 3 种子确认，只有筛查方向成立、冻结比较方案后再运行。若入选臂不在 confirm 列表，先按实际候选改确认列表。旧 ID/OOD 已多轮读取，最终需另留未用场地。

```bash
python -u scripts/flow18.py sweep --records 0 --workers 4 > "$R/sweep_all.log" 2>&1
python -u scripts/flow18.py run confirm --name confirm18 --seeds 17 29 43 --splits test_id,test_ood --gpus 0 1 --jobs 2
```

## 5　最后打包上传

一键路线已打包。补跑任一任务后，等同轮所有任务结束，进入 v18 代码目录，在原环境执行下方一条命令。即使有缺项也可归档。上传 /data0/senzeyu2/TaskFlow-WM/runs/TaskFlow-WM-R18-upload.zip。压缩包包含汇总、配置、选定的匿名场景差值、图、日志尾部与缺项，不含权重、原始轨迹、逐点本地文件或扩搜缓存。

```bash
TF_HOME=/data0/senzeyu2/TaskFlow-WM python scripts/flow18.py pack
```
