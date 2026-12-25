# TaskFlow-WM v16 服务器操作单

本轮分三条线。先恢复 v15 真实同版确认，另跑 v16 机制筛查。原始地图与含路口开发集可以独立推进。所有新结果写入 /data0/senzeyu2/TaskFlow-WM/runs。下列命令在安装了原工程依赖的 taskflow-wm 环境执行。未访问或改动你的服务器。

## 1　串行准备，只做一次

推荐将新版本完整解压到独立代码目录，保留旧 Git 工作树。把下载的 zip 放在 /home/senzeyu2/code 下。如果已经通过 Git 更新原代码，直接进入实际工程根目录，跳过 unzip。以下默认旧工程仍叫 TaskFlow-WM。

```bash
cd /home/senzeyu2/code
unzip TaskFlow-WM-v16.zip
cd /home/senzeyu2/code/TaskFlow-WM-v16
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export R="$TF_HOME/runs"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset TF_REINDEX
python -c 'import numpy,pandas,torch; print(torch.__version__,torch.cuda.device_count()); assert torch.cuda.device_count()>=2'
nvidia-smi
df -h /data0 /home
python scripts/storage16.py
```

**迁移与训练串行。** 如果两棵目录已移完且不需要旧路径兼容，跳过下一条。需要迁移或补建旧链接时，先停止一切读写旧目录的实验，确认 /data0 已挂载、空间足够。再执行以下命令。

```bash
python scripts/storage16.py --apply
```

默认源为 /home/senzeyu2/code/TaskFlow-WM 下的 runs 和 data，目标为 /data0/senzeyu2/TaskFlow-WM 下的同名目录。脚本复制已有内容并按校验和检查。若同名文件内容不同会停止，保留两边。成功后把旧树在原位置改名为带时间戳的 before16 备份，旧路径链接至新树。不删除备份，故 /home 暂不释放空间。若已手动移动，补链接即可。已有指向其他位置的符号链接须先核对。脚本可重入，路径逐棵处理。校验后旧归档的绝对路径仍有效，新的代码和报告走新根目录。不要为了改旧路径重写 manifest、历史 config 或 cohort 内容。

```bash
mkdir -p "$R/round16"
python scripts/flow16.py doctor
python scripts/flow16.py labels
python scripts/flow16.py plan confirm15
python scripts/flow16.py plan core gate discovery event --name screen
```

doctor 中 matched 为 validated 表示同版预检通过。未做 wide 时其项显示缺失正常。旧版 manifest、index、训练代码摘要应分别以 9d48f4ee89、bda0083a4c、a55c7afb3f 开头。全长见 doctor.json。预检另重算 NPZ 摘要，对每个分片逐项核 SID 和轨迹 ID 顺序，不等于对原始数据每个浮点值做内容校验。目录截图中的 v15_confirm 可保留，下面在新目录重新建队列。无标签时 labels 返回 unscored 是预期结果。

## 2　最短执行路线，和第 3 节二选一

在 matched 数据和索引存在且一致时执行。仅缺 index15 时 prepare 会新建。若不一致先看第 5 节。用默认 3 进程/卡并行，两个 GPU 训练队列按顺序运行。脚本内部自动检查已有输出和锁。重试同一命令即可复用同计划已完成项。

```bash
JOBS_PER_GPU=3 nohup bash scripts/start16.sh > "$R/round16/start.log" 2>&1 &
echo $! > "$R/round16/start.pid"
tail -f "$R/round16/start.log"
```

Ctrl+C 只停止 tail。脚本先核查数据和缓存、梯度，随后将 CPU 诊断与 v15 的 27 个确认任务并行。等两者结束再执行去重后的 43 个 v16 配置，最后自动打包。若 CPU 诊断失败仍会跑不依赖过滤的 38 项，记录为 without_filter 并以非零状态退出。若 v15 同版校验失败但数据和当前索引互相一致，v16 独立筛查仍可运行。诊断修好后可单跑 discovery，跨目录相同种子不能当新样本。若仅需 v16 可设 CONFIRM15=0。脚本不自动重建大规模 wide 或重复全图检索。

## 3　分步执行和并行关系

**下表是依赖顺序，不要同时启动一键与分步版。**

| 作业 | 依赖 | 可以并行的作业 |
|---|---|---|
| 存储迁移 | 停止正在写旧目录的实验 | 无 |
| matched prepare | 迁移完成，有 NPY | 原始图 graph，独立标注 |
| diagnose | matched 索引有效 | confirm15 和不含 discovery 的筛查 |
| confirm15 | matched 索引与旧版一致 | CPU 分支；和 screen 共用 GPU 时按总并发数限流 |
| screen 四阶段合并 | diagnose 已完成 | graph；各模型自动并行 |
| wide prepare | 真实原始库与 protobuf | 可独立于 matched，建索引时也要使用 GPU |
| wide zone | wide 的数据与索引就绪 | 独立标签工作 |
| report、pack | 所需作业已停或完成 | 不与写相同目录的作业并行 |

```bash
python scripts/flow16.py prepare
python scripts/flow16.py diagnose > "$R/round16/diagnose.log" 2>&1 &
diag_pid=$!
python scripts/flow16.py run confirm15 --gpus 0 1 --jobs 3
wait "$diag_pid" && python scripts/flow16.py run core gate discovery event --name screen --gpus 0 1 --jobs 3
```

confirm15 复用未经改动的 taskflow.experiment15，9 个配置 × 17/29/43，12 轮、warmup 2、batch 32、4 样本，test_id 和 test_ood。v16 用独立 tf16.experiment，初筛统一 .02 平滑、8 样本，seed 17、val，训练步长与轮数同 v15。两套结果不要拼成同一因子表。评估 batch 8，默认每训练进程 1 个数据 worker。v16 新队列训练前会抽真实数据检查所有入队模型的前向、梯度、未来信息边界和评分。先出现一串 checked 才会开始并发。

两张 A30 的进程数不能按 24,576/400 估算。上轮日志的最大 peak_mb 为约 344 MiB，记录的是训练阶段 Torch 已分配张量峰值，未含 CUDA 上下文、保留池、额外采样评估及每个进程的数据缓存。先每卡 3 个，检查显存峰值、CPU、/dev/shm、I/O 和单位时间完成任务数。充足时下一次试每卡 4 个。宽图或 16 样本建议每卡 1–2 个起。改 --jobs 可重入同一计划，改 --workers、--samples、--splits、--seeds 或阶段集合要用新 --name。不要叠加两个都用满两卡的独立队列。

```bash
watch -n 3 nvidia-smi
df -h /dev/shm /data0
find "$R/round16" -name done.json | wc -l
```

只想先看较小的 17 项筛查可用下面第一行代替 screen。三种子扩展只在方案冻结后做，第二行是可选的研发复核。和 screen 有重复，不能当独立种子。

```bash
python scripts/flow16.py run short --name short_val --jobs 3
python scripts/flow16.py run short --name short_devcheck --jobs 2 --seeds 17 29 43 --samples 16 --splits test_id,test_ood
```

重点查 matched/jobs/队列名 下的 status.json、summary.csv、paired.csv、各任务 log。paired 前减后，四项为第一对减第二对，@ 后是同权重回放。负差对损失有利，对命中率相反。风险组只在事件模型出现。首拍压力差应接近零。onset 是事实速度变化确认，reset 是参考替换确认，pressure 是模型敏感度，三者不可互换。

## 4　地图和扩样，独立分支

没有 labels.ndjson 不影响训练。默认 score 位于 round16/score.json，不覆盖旧文件。只有审阅者独立看地图和历史后，才可把 graph15/blind.ndjson 的副本填成 labels.ndjson。每行保留 scenario_id、track、stratum、acceptable。正例为一个或多个 [较小车道 ID,较大车道 ID,按较小 ID 车道弧长排序的从零开始交点序号]，阴性为空数组，未知为 null。不能把候选本身当标签。正式评分和下一条 graph 命令彼此独立。

```bash
python scripts/flow16.py labels
# 仅在已有独立标注时使用
python scripts/flow16.py labels --labels "$R/graph15/labels.ndjson"
```

**可与第 2 节并行。** 使用真实 TFRecord 的训练分支，重算候选及观测横穿弱覆盖。使用新的空目录 round16/graph2000。与旧 500 条同种子，不能相加。导出不对外发送。若同目录已完成，保留即可。

```bash
python -c 'from waymo_open_dataset.protos import scenario_pb2'
nohup python scripts/flow16.py graph --records 2000 > "$R/round16/graph2000.log" 2>&1 &
echo $! > "$R/round16/graph2000.pid"
```

**可选且耗时，建议先完成 matched。** 若 data/womd15_wide/manifest.json 不存在，以下 prepare 会在新数据盘按 60,000/10,000 条原始记录、48 车、768 车道段、96 冲突点、holdout-layout none 新建含路口开发集。已有 manifest 时沿用。数据和索引分开核验，不能拿 matched 索引套用。首次看支持量，若 train/val 没有可评分的共享角色，先扩大或修检索，不必解释零激活模型。

```bash
python scripts/flow16.py prepare --profile wide --gpus 0
python -m json.tool "$R/index15w/cohort.json"
python scripts/flow16.py run zone --profile wide --name zone_val --jobs 2
# 可选，对真实换绑做扩样复核
python scripts/flow16.py run core event --profile wide --name wide_core --jobs 2
```

wide 的测试只可指定 --splits test_id。若另跑 discovery，先执行 python scripts/flow16.py diagnose --profile wide。wide 的预处理和诊断会占用大量主存，特别是提取逐帧数据时，不建议与另一套过滤器并跑。

## 5　报错、重试及路径修复

- 27 个旧日志的共同源头是 manifest 文件字节摘要与 index15/cohort.json 的 data_sha 不同。仅移动目录并保持文件原样不会改变摘要。可能是 shell 遗留的 DATA 与 INDEX 配错、不同版本分片或 manifest 被重写。失败任务连 config 都没写，无法从日志确定具体是哪一种。新入口独立指定 profile，忽略旧 DATA、INDEX、BASE、LATENT。不要删校验。
- doctor 显示匹配且训练中途退出时，先查该目录的 log，排除 OOM、磁盘或进程限制。确认进程已停，再以相同命令重启，可下调 --jobs。未完成子目录自动移入同 profile 的 incomplete，重新从该配置首轮拟合。已完成配置校验后跳过。这个入口不做 epoch 级续训，不移动历史 v15_confirm。
- 如果数据与原始 v15 的摘要不符，先找回原分片与原 manifest。若只有另一份正确的真实 matched 分片，改用下列独立复现实验。TF_REINDEX=1 使用 index16、filter16、matched_reindex，不覆盖旧文件。--replicate 只放宽与上传旧版指纹的完全相等要求，数据和当前索引的摘要及顺序仍须一致。保留新实验身份。
- 若仅缺索引而数据正确，直接 prepare；若索引或过滤器生成中断，保留残缺目录并用新路径重建，勿把半成品冒充完成。诊断输出缺 diagnostics.json 时，在没有写进程的情况下把该 diagnostics 子目录改名留档再重跑。没有完整任务时不会生成虚假汇总。

```bash
export TF_REINDEX=1
python scripts/flow16.py prepare
python scripts/flow16.py diagnose
python scripts/flow16.py run confirm15 --replicate --name replicated15 --jobs 3
python scripts/flow16.py run core gate discovery event --name screen_rebuilt --jobs 3
unset TF_REINDEX
```

如想补收服务器已完成的旧 b64 或 wide 结果，先确认各自目录有 done.json。始终分开汇总，避免与 matched 配错。若旧版某些任务根本没有创建子目录，旧汇总不知道计划总数，仍需按实际完成数核查。

```bash
for b in v15_b64 wide15 wide15confirm; do
  if [ -d "$R/$b" ]; then
    python scripts/report15.py --base "$R/$b" --graph "$R/graph15"
  fi
done
```

## 6　最后回传，只需一个压缩包

所有希望纳入的任务停下或跑完后执行。若希望先查看中途结果，在队列已停止时运行 python scripts/flow16.py report。pack 会重新检查计划中的缺失任务，生成或更新必要的汇总，并校验 zip。包含各计划、状态、摘要、配对、训练记录、日志末尾、cohort、观测/发现/地图统计及已补出的旧汇总。不打包真实轨迹、逐场景评分、NDJSON、NPZ、权重或人工标签。日志和配置可能含本机目录名。回传 /data0/senzeyu2/TaskFlow-WM/runs/TaskFlow-WM-R16-upload.zip。

```bash
python scripts/flow16.py pack
```
