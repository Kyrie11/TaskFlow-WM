# V19 双 A30 运行单

复用原环境、真实 WOMD、/data0/senzeyu2/TaskFlow-WM/data/womd_v11_matched 和 runs/index15。输出位于 /data0/senzeyu2/TaskFlow-WM/runs/round19。无需旧权重、安装 matplotlib 或人工 labels.ndjson。将 TaskFlow-WM-v19.zip 放到 /home/senzeyu2/code。

## 1　先串行检查

```bash
cd /home/senzeyu2/code
unzip -n TaskFlow-WM-v19.zip
cd /home/senzeyu2/code/TaskFlow-WM-v19
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export WOMD_ROOT=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
export R="$TF_HOME/runs/round19"
export Q="$R/matched/jobs/screen"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset TF_REINDEX
mkdir -p "$R"
python -c 'import torch,pandas,numpy; from waymo_open_dataset.protos import scenario_pb2; print(torch.__version__,torch.cuda.device_count()); assert torch.cuda.device_count()>=2'
nvidia-smi
df -h /data0 /dev/shm
python research/round9/selftest.py
python scripts/flow19.py doctor
python scripts/flow19.py plan rep task response --name screen
```

自测第一行故意用空队列复核缺项处理，会显示 No completed jobs。最后应出现 planning schema and regret tests passed。核对 matched 为 validated，计划 25 项。若原始数据目录不同，改 WOMD_ROOT。重入时不要覆盖正在运行的源码。默认 index15 已在 R18 通过，不用重建。若有意使用 index16，单独设置 TF_REINDEX=1，同时将 Q 改为 "$R/matched_reindex/jobs/screen"，不要混用两种索引。

## 2　推荐一键启动

```bash
JOBS_PER_GPU=2 CPU_JOBS=3 RECORDS=10000 REPEAT=1 SMALL=1 \
nohup bash scripts/start19.sh > "$R/start.log" 2>&1 &
echo $! > "$R/start.pid"
tail -f "$R/start.log"
```

Ctrl+C 只结束 tail。启动脚本会先执行 doctor，随后按以下依赖执行。

| 阶段 | 任务 | 并行或串行 |
|---|---|---|
| CPU 诊断 | 固定切换队列、残差代理、原始地图扩搜和航向候选 | 与 GPU 队列并行，扩搜默认 3 个进程 |
| GPU 预检 | 真实小批次、反传、标签隔离、因果时钟、概率和与 CE/BCE 梯度 | 在正式训练前串行 |
| screen | 25 个去重模型，种子 17，val，20 步，8 条样本 | 每张 A30 两进程，共四个任务并发 |
| calibration | 使用刚完成的 3 个权重，16 条样本、7 种尺度 | 等 screen 成功，单独占 GPU 0 |
| gradients | Base、Mark、Cut、NoCE，种子 29、43，共 8 项 | 与 screen 串行，内部双卡并发 |
| pooled | 复用 screen 的 17 与 gradients 的 29、43，共 12 个已有训练结果 | 等待两批结果，不再训练 |
| quarter | 6 个模型，固定 25% 训练场景，种子 17 | 前述 GPU 阶段结束后，内部双卡并发 |
| pack | 汇总、日志、诊断和图 | 等待 CPU 与 GPU 阶段结束 |

默认共 39 次训练，其中 6 次只使用四分之一训练场景。全套尚无端到端运行计时。若需先看主要方向，用 REPEAT=0 SMALL=0 启动，仅执行 25 项与诊断。若只想先检查新分支，可在一键运行前单独执行短训练，另存 smoke19。

```bash
python scripts/flow19.py run smoke --name smoke19 --gpus 0 1 --jobs 1
```

## 3　分步运行或恢复，已一键执行时不重复

以下命令均在第 1 节环境和 v19 目录执行。两项 CPU 任务可同时后台执行，亦可与 GPU 并行。不要并行启动多个 sweep，它们共享分片缓存。默认用相同原始训练文件和顺序复核 10,000 条。输出 sweep10000。此轮使用 zones 自动审计，默认不重跑已经完成的旧 graph2000。

```bash
python -u scripts/flow19.py latent > "$R/latent.log" 2>&1 & L=$!
python -u scripts/flow19.py sweep --records 10000 --workers 3 > "$R/sweep.log" 2>&1 & S=$!
```

以下 GPU 命令依次执行，前一项成功再进入下一项。选取需要补跑的行即可。默认每卡两任务，CPU 繁忙或显存告警时降低 --jobs。不要同时运行两条双卡训练命令。

```bash
python -u scripts/flow19.py run rep task response --name screen --horizon 20 --seeds 17 --gpus 0 1 --jobs 2 --workers 1 --eval-batch 16
CUDA_VISIBLE_DEVICES=0 python -u -m tf19.calibrate --queue "$Q" > "$R/calibration.log" 2>&1
python -u scripts/flow19.py run repeat --name gradients --horizon 20 --seeds 29 43 --gpus 0 1 --jobs 2 --workers 1 --eval-batch 16
python scripts/flow19.py pool
python -u scripts/flow19.py run efficiency --budget 25 --name quarter --seeds 17 --gpus 0 1 --jobs 2 --workers 1 --eval-batch 16
```

若本终端先前启动了两项 CPU 后台任务，在打包前等待它们。

```bash
wait "$L" || tail -50 "$R/latent.log"
wait "$S" || tail -50 "$R/sweep.log"
```

重复同一 run 命令会跳过完成项，归档不完整目录后只重训缺项。改变代码、种子集合、预算、样本数或批量时换 --name，跨队列 pool 只认上述固定目录及相同配置。训练中断时未写完的单项从头开始。只需要重新生成对比表时等作业全部结束再运行 python scripts/flow19.py report，之后单独执行 pool 重建跨队列结果。pack 能保存缺项。即使 CPU 或校准失败也请保留日志。

## 4　核查结果

```bash
tail -25 "$R"/{start,sweep,latent,calibration}.log
find "$Q" -name done.json | wc -l
cat "$R"/matched/jobs/{screen,gradients,pooled,quarter}/status.json
ls "$R"/sweep10000/zones.* "$R"/matched/{latent.json,cohort19.csv,residual19.csv} "$Q"/calibration.*
```

仅在默认完整路线结束后四个 status 都会存在。正常完成数依次为 25、8、12、6。另查以下文件。

| 路径，均从 round19 起 | 优先看什么 |
|---|---|
| matched/jobs/pooled/paired.csv | 三种子对比的 per_seed 与场景区间，重点 Cut 对 Mark 与 Base |
| matched/jobs/screen/*/gradient.jsonl | 部分训练臂的 CE 与运动梯度，零范数余弦为空 |
| matched/jobs/screen/paired.csv、guard.csv | Gold-gap、Split、Rule、同权重重放、差中差及相对 ADE 上界 |
| matched/jobs/screen/calibration.csv、calibration.json | 两折选择结果、误漏报、区间覆盖和宽度 |
| matched/jobs/quarter/config 所在各子目录 | 各臂 config.json 的 train_scenes、train_ids_sha 与完整组差异 |
| matched/cohort19.csv、residual19.csv | 三窗口同事件及代理状态的留出差。样本为零时只报缺证 |
| sweep10000/zones.csv、zones.json、zones.svg | 所有地图交点诊断、原搜索、航向补充的命中增减 |

若近同时组仍少，可在前一次 sweep 完成后追加更大预算。0 表示所有符合过滤条件的标准 training 记录。全库可能很慢，先比较 10,000 条上的新增与挤出，再决定是否扩到全量。各次分母重叠，不相加。

```bash
python -u scripts/flow19.py sweep --records 50000 --workers 4 > "$R/sweep50k.log" 2>&1
```

ID/OOD 多种子复核不自动运行。冻结候选后使用 confirm 队列，预置为 12 臂共 36 个训练任务。旧 ID/OOD 并非未用盲测。下列命令只在筛查完成且确认预置清单合适后执行。

```bash
python scripts/flow19.py plan confirm --name confirm19 --seeds 17 29 43 --splits test_id,test_ood
python scripts/flow19.py run confirm --name confirm19 --seeds 17 29 43 --splits test_id,test_ood --gpus 0 1 --jobs 2
```

## 5　独立规划评价接口，当前可跳过

只有获得独立评价器对所有候选的共同仿真结果后才使用。pred.csv 表头为 scene,candidate,model,pred_cost，每个模型每场每候选一个预测期望成本。truth.csv 表头为 scene,candidate,sim_seed,eval_cost，每个候选至少两个共同仿真种子，成本越低越好。模型名和标识符自定，下面假设基线名为 base。程序校验共同候选与配对种子，不验证仿真器是否真正独立，须由实验协议保证。无需为了运行 V19 人工制作这两份文件。

```bash
python -m tf19.planning --pred pred.csv --truth truth.csv --baseline base --out "$R/planning"
```

## 6　最后打包

一键路线会自动打包。补跑结束后，在 v19 工程根目录执行下面一条命令。请上传 /data0/senzeyu2/TaskFlow-WM/runs/TaskFlow-WM-R19-upload.zip。内含汇总、匿名逐场景差、配置、状态、梯度摘要、诊断和日志尾部，不含训练权重、原始轨迹和分片缓存。

```bash
TF_HOME=/data0/senzeyu2/TaskFlow-WM python scripts/flow19.py pack
```
