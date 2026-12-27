# TaskFlow-WM V21 ｜ 双 A30 操作单

## 一、先串行准备

把 TaskFlow-WM-v21.zip 放到 /home/senzeyu2/code，激活已有的 taskflow-wm 环境。请用原 V20 服务器结果目录，上传的摘要压缩包不含训练权重、分臂验证明细或原始 WOMD，无法替代它。首次执行下列准备命令，新终端需要重新执行 cd 和 export。

```bash
cd /home/senzeyu2/code
unzip -n TaskFlow-WM-v21.zip
cd /home/senzeyu2/code/TaskFlow-WM-v21
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export WOMD_ROOT=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export R="$TF_HOME/runs/round21"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset TF_REINDEX
mkdir -p "$R"
python -c 'import torch,numpy,pandas; print(torch.__version__,torch.cuda.device_count()); assert torch.cuda.is_available()'
nvidia-smi
df -h /data0 /dev/shm
python research/round11/selftest.py
python scripts/flow21.py doctor
python scripts/flow21.py plan core event --name main
python scripts/recheck21.py plan
```

主线需要 matched 为 validated，数据与索引为 data/womd_v11_matched 和 runs/index15。补跑角色需要 wide 为 validated，使用 data/womd15_wide 与 runs/index15w。doctor 输出会列出失败原因，不要编辑哈希。新主线计划 11 项，V20 复验 23 项。几何支路需原始 training TFRecord 和 waymo_open_dataset 的 Scenario protobuf。只有该支路依赖原始文件。无需 labels.ndjson，不需要人工标注或合成数据。

## 二、推荐自动调度

准备完成后在同一终端执行。默认不运行 ID/OOD。首次若只想做 V21 机制筛选可将 REPEAT 改为 0，之后恢复 1 会补上三种子复验。请勿同时启动下面的一键版和手动队列。

```bash
GPU_IDS="0 1" JOBS_PER_GPU=2 RECOVER=1 FROZEN=1 REPEAT=1 RECORDS=2000 nohup bash scripts/start21.sh > "$R/start.log" 2>&1 &
echo $! > "$R/start.pid"
tail -f "$R/start.log"
```

Ctrl+C 只退出 tail。脚本锁定 round21/.start.lock，避免重复启动。每阶段先按 nvidia-smi 的真实空闲显存选卡，要求至少 1024+4096×并发数 MiB。默认两张卡各两个进程，最多四项同时运行。没有符合条件的卡时降至每卡一项再检查。双并发队列失败会尝试单并发重跑一次，未降低批量或改变种子。显存检查只在阶段入口进行，无法预留显存。有其他任务长期占用一张卡时设置 GPU_IDS="0" 或 "1"。旧日志里的 400 MB 不能代表训练峰值。可通过 train.jsonl 中 peak_mb、每项 timing.json 和 nvidia-smi 判断吞吐。

|阶段|依赖和并行关系|产生的关键结果|
|---|---|---|
|历史汇总|CPU，读取 round20/old 和 focus_main 的原始 CSV|old、focus_main 下的 factor_summary.csv，明确保留 null|
|状态与冲突几何|两条 CPU 支路并行，和 GPU 队列同时运行|state 下 memory21、innovation21，geometry 下 physical21.csv、physical_pairs.csv 和 physical21.svg|
|角色补跑|单张空闲卡，RECOVER=1|仅在原 round20/wide/jobs/roles 计划中补 prior-mod_17，旧未完成目录移至该 profile 的 incomplete。已完成项目保留。这是唯一会更新 round20 的步骤|
|V21 主线|11 项并行，按上述显存条件排队|matched/jobs/main 下 summary、paired、guard、cluster、status，种子 17|
|事实风险|等主线权重产生，单卡|主线 risk_17/risk21.csv 与 risk_scene.csv。缺臂跳过，需 Base|
|冻结主干|独立依赖 round20/matched/jobs/main/prior-maint_17/best.pt，自动脚本为控显存串行运行|frozen/frozen21.csv，三种响应各训练 3 轮|
|V20 三种子|主线后另开队列，10 臂补 29、43，加 Rule-Maint 三种子|replication/matched/jobs/rep。保留原 V20 源码摘要，新增结果写在 round21|
|合并和单车重放|等复验全完成，复用原 main 的 17，合计 11×3 臂，4 臂另做 8 路单车干预|replication/pooled 和 replication/factor_summary.csv。需原种子 17 的逐臂 val__*.csv 与 best.pt|
|打包|等待 CPU 和 GPU 结束|runs/TaskFlow-WM-R21-upload.zip，含不完整状态与日志尾，原始轨迹和权重不打包|

若缺 wide 可令 RECOVER=0，缺旧权重可令 FROZEN=0 REPEAT=0。默认会尝试所有支路。单项失败仍继续其他支路并尽量打包，start.log 中出现 Incomplete 需查对应日志。故障修复后重新执行同配置，GPU 训练以 done.json 为单位跳过，未完成项归档后从头训练。CPU 诊断、冻结拟合和评估会重新执行。修改实验配置请另起 --name，避免旧计划与新结果混合。锁、权限或环境初始化失败可能提前退出，仍可手动打包。

## 三、手动分步与补跑

以下命令为替代方案。只在对应 GPU 空闲时按需执行，手动指定卡数时不会自动检查显存。smoke 为可选 3 轮小队列。CPU 两条可以与后续队列并行。主训练后跑风险，复验后先合并再单车干预。若旧版只缺 prior-mod，recover 命令会自动检查原计划，拒绝意外的缺项。

```bash
python -m tf21.geometry --root "$WOMD_ROOT" --out "$R/geometry" --records 2000 >"$R/geometry.log" 2>&1 &
G=$!
python -m tf21.innovation >"$R/innovation.log" 2>&1 &
S=$!
python scripts/recheck21.py recover --gpus 0 --jobs 1
python scripts/flow21.py run smoke --name smoke21 --gpus 0 1 --jobs 1
python scripts/flow21.py run core event --name main --seeds 17 --gpus 0 1 --jobs 2
CUDA_VISIBLE_DEVICES=0 python -m tf21.risk --queue "$R/matched/jobs/main"
CUDA_VISIBLE_DEVICES=0 python -m tf21.frozen
python scripts/recheck21.py repeat --gpus 0 1 --jobs 2
python scripts/recheck21.py pool
CUDA_VISIBLE_DEVICES=0 python -m tf21.replicate_focus
wait "$G"
wait "$S"
```

如需单独恢复历史八路径表，执行以下命令。

```bash
for t in old focus_main; do
  mkdir -p "$R/$t"
  cp "$TF_HOME/runs/round20/$t/focal20.csv" "$R/$t/"
  if test -f "$TF_HOME/runs/round20/$t/curvature20.csv"; then
    cp "$TF_HOME/runs/round20/$t/curvature20.csv" "$R/$t/"
  fi
  python -m tf21.aggregate "$R/$t"
done
```

V21 新臂与 V20 复验的退出定义不同，分开报告。确认新臂前可选执行以下独立队列，成本为满量 33 项与四分之一数据 11 项。multi 会重新计算 17。四分之一数据固定轮数，只用作小数据筛选。筛选后再固定算法、倍率和训练预算，正式测试另起名称。不要据验证集最好的倍率挑选赢家。

```bash
python scripts/flow21.py run core event --name multi --seeds 17 29 43 --gpus 0 1 --jobs 2
python scripts/flow21.py run core event --name quarter --budget 25 --seeds 17 --gpus 0 1 --jobs 2
```

## 四、验收与回传

优先查看主线和复验的 status.json、paired.csv、guard.csv。主线先比较 Base、Nom、Rest、Direct，再比较 Refresh-Maint、Range、Off。换绑重点看 risk19 的 brier_three、time_joint19，exit_open、exit_new、moving_change 的 ADE，same10 的 post1_5_ade 和 post6_10_ade，以及 Dual 关闭空分支的同权重对照。统计中 primary 训练臂保存三档噪声，重放只保存原尺度。V20 复验优先看 Rule/Prior × Off/Maint 交互和单车释放减接管。几何图深色为车身与高度满足且到达差 ≤2 s，浅色为候选非空。未发现高度样本时不能视为通过。

只更新主线汇总可在训练进程退出后运行 python scripts/flow21.py report。若不完整也请保留日志。打包时不要与训练并发，默认产物为 /data0/senzeyu2/TaskFlow-WM/runs/TaskFlow-WM-R21-upload.zip。以下是独立打包命令。

```bash
cd /home/senzeyu2/code/TaskFlow-WM-v21 && TF_HOME=/data0/senzeyu2/TaskFlow-WM python scripts/pack21.py
```
