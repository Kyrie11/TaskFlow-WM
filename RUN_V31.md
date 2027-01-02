# TaskFlow 复现实验与机制检验

本轮保留原模型、原实验指纹和数据位置。没有重新训练完整世界模型。以下命令在仓库根目录、原训练环境里执行。服务器上须保留完整的 round30 权重和表格、round29 的 latent 和 hybrid 来源、round22 配置、index15 和已处理数据。上传用的报告不含模型权重。

## 执行顺序

1. 先看计划和只读校验。校验会在 round31 输出诊断，不改动源作业。失败时查 audit.json，缺文件与指纹变化是两类问题。请勿修改哈希或新建空标记。

~~~bash
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
bash scripts/start31.sh plan
bash scripts/start31.sh audit
~~~

2. 首选一次执行。脚本按顺序校验、运行三种子短实验、补齐旧模型 ID 和 OOD 评测、做配对汇总并打包。只有旧验证完整才会启动，不会自动重训旧验证。已有签名和校验和正确的作业会跳过。

~~~bash
GPUS=0,1 JOBS=4 WORKERS=1 PROBE_BATCH=12 bash scripts/start31.sh all
~~~

3. 若先看短实验，用下面第一行代替 all。待其结束后用第二行补旧模型。不要并行启动两个调度器。probe 内按卡并行，每张卡同一时间一个进程，种子 17 和 43 依次用第一张卡，29 用第二张。replicate 在每卡并发 JOBS 个作业，默认两卡合计 8 个。ID 与 OOD 共 54 个作业、102 张表，均复用原权重。短实验本身只使用训练和验证，不自动将新选择器用于 ID 或 OOD。

~~~bash
bash scripts/start31.sh probe
GPUS=0,1 JOBS=4 bash scripts/start31.sh replicate
~~~

4. 补包和定位。完整运行已经打包。手动 pack 即使有种子缺失也会输出诊断包并返回非零，必须查看 missing、replication 和 old_bundle_error。旧包缺失时先执行旧打包命令，再执行新打包命令。旧脚本按已有复制标记决定包含的划分。上传 latest.json 中 folder 指向目录内所有 ZIP 和 upload.json。

~~~bash
bash scripts/start31.sh pack
cat /data0/senzeyu2/TaskFlow-WM/runs/round31/latest.json
~~~

## 故障、资源与兼容性

- 入口固定旧实验 BATCH=32、EVAL_BATCH=8，旧 latent、hybrid、unpriced 用 16。更改它们会破坏原复现签名。PROBE_BATCH 只用于新探针，改变它会重算短实验。JOBS 表示每张卡的进程数。650 MiB 只是某类单作业占用，旧日志峰值分配最高约 848 MiB，不含所有 CUDA 上下文和主机开销。先用 4，GPU 利用率低且 CPU、内存与磁盘有余量时，可在下一次启动尝试 6。根据单位时间完成的场景数取舍。
- 旧 smoke 使用单独入口，实际只评一个选模场景，但核验完整的 92 个保留键。原 tf20 到 tf30、taskflow 未改，code(30) 为 a2ffea5cda51c82c5707d608021cad3e96d926acd9f26b9208c4b8748ee3ae9d。只更新脚本和 tf31。不要调用原 tf30.train 的裸 smoke 命令绕开启动器。
- 若 audit 仅报告缺失的旧验证作业，确认服务器上的父权重、数据、提交和原配置正确后可单独执行 BATCH=32 EVAL_BATCH=8 bash scripts/start30.sh resume。旧调度器会把无效目录改名留存再重跑，存在 replication.json 时也会继续评测。若全体签名失配先解决来源问题，避免批量重跑。
- 每次对比使用完整 3 个种子。新输出在 runs/round31，旧复制输出在 runs/round30。压缩包不含权重与原始轨迹。R31-probe.zip 内的 summary.csv、value.csv、selector.csv 和分种子的 scores.csv.gz、selector.csv.gz 可直接分析。done.json 中 mix 权重依次对应保持、匀速、截断匀加速、直接指针、历史条件轨迹。geomix 仅允许前三项。路径分数和近距代价的单位为米，速度 MAE 为 m/s，控制差为内部坐标。selector.csv 的差值均为所选方案减去 latent，task_minus_disagreement 为额外资源特征带来的变化。负为好，choice 是选中 hybrid 的比例。
- 首次启动可运行 PYTHONPATH=. python tests/test_round31.py。CPU 合成场景只检验机制、隔离、回归和打包，不代替正式评测。git 补丁中的入口可以用 bash 运行。
