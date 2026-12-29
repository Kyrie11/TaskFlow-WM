# V26 双 A30 操作单

## 1　开发机串行合入

在与上传的 TaskFlow-WM.zip 对应的 Git 仓库根目录执行。下载的补丁放在仓库上一级。完整工程压缩包是另一种交付方式，包含历史代码和本轮 CSV。补丁仅包含代码、文档、决策和复算脚本，便于 Git 传输。

```bash
git status --short
git apply --check ../TaskFlow-WM-v26.patch
git apply ../TaskFlow-WM-v26.patch
git add pyproject.toml decisions.csv docs/TaskFlow-WM-R16.md docs/RUN_NEXT_V26.md \
  scripts/flow25.py scripts/graph_report.py scripts/report15.py scripts/recover25.py \
  scripts/flow26.py scripts/start26.sh scripts/audit26.sh scripts/round26.sh \
  tf26 tests/test_round26_cpu.py research/round16/extra.py
git diff --cached --stat
git commit -m "Repair R25 summaries and add V26 calibrated task and event experiments"
git push
```

如果 check 报冲突，先核对本地差异。不要对修改过的代码强制覆盖。无需提交 runs、data 或权重。不改历史 taskflow 与 tf20–25 的 .py 文件，也不要对其批量格式化或转换换行符，防止历史指纹失效。

## 2　服务器串行准备

先停掉使用旧目录的写进程。以下都在服务器原仓库根目录执行，沿用此前可以跑 start25 的环境。

```bash
cd /home/senzeyu2/code/TaskFlow-WM
git pull --ff-only
conda activate taskflow-wm
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export GPUS=0,1 JOBS=3 WORKERS=1
unset TF_REINDEX
python scripts/storage16.py --old "$PWD" --new "$TF_HOME"
df -h /data0
```

R25 日志显示旧权重已在 data0。若本地 runs、data 已是正确链接可跳过迁移。若原目录仍有文件，或已手动移完而原处缺少链接，执行下一组。迁移会保留旧副本，校验后只把旧目录改名并建兼容链接。若目标有同名异内容文件会停止；不要删除备份或强制合并。备份占用原盘空间。若目标仍在拷贝中，先等待复制结束。

```bash
python scripts/storage16.py --old "$PWD" --new "$TF_HOME" --apply
readlink -f runs data
test runs -ef "$TF_HOME/runs" && test data -ef "$TF_HOME/data"
python tests/test_round26_cpu.py
bash scripts/start26.sh plan
bash scripts/start26.sh doctor
```

doctor 核对 data/womd_v11_matched、runs/index15 的散列与 sid/ids 顺序、round22/matched/jobs/main/refresh-maint_{17,29,43} 的配置、round25/jobs/offset_{17,29,43} 的 done.json 与 last.pt、strong/offset 的原始评分表，并逐卡分配测试张量。旧相对路径和旧绝对路径经链接兼容，新任务显式传入新根目录。不会改写旧配置或索引。仅有本次上传的 ZIP 无法代替服务器的模型权重和数据。

## 3　推荐一条命令执行

```bash
GPUS=0,1 JOBS=3 WORKERS=1 bash scripts/round26.sh
```

- 串行先运行 doctor 和无标签状态记录。随后 R25 汇总修复、CPU 审计和 GPU 队列三路并发，写入分开的目录。
- GPU 队列先做 15 个真实批次冒烟任务，全部成功进入 45 个主任务、108 张验证表。默认再串行切到跨域复验阶段，9 个固定模型 × 3 种子 × 2 域，共 54 个只读权重的评分任务。各阶段内部按模型和种子分配，两张卡每卡 3 个进程，不要重复启动。每个训练任务按批次、训练、检查、评分、成功标记串行。主训练每个新增分支跑 4 轮。复验不重新调参。
- CPU 审计依次做 support、discovery、conflict。原始 Scenario 目录默认为 /data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario，必要时 export WOMD_ROOT=实际目录。冲突模块沿用 waymo_open_dataset.protos.scenario_pb2，其他两项使用已处理数据。若缺少原始记录或 protobuf，GPU 可独立完成。
- 三路结束再打最终包。脚本会在有失败时返回非零并保留诊断。R25 修复也会生成一份新的历史包，最终 R26 只带上其汇总，不必重传 11 个 R25 场景包。
- 仅想先验证可执行 REPLICATE=0 bash scripts/round26.sh，首次进入复验前有效。只跑 GPU 用 bash scripts/start26.sh all，随后 bash scripts/start26.sh replicate。仅跑 CPU 用 bash scripts/audit26.sh all。手动分路时不再启动总脚本。

R25 的 offset_17 峰值约 464 MiB，surface_17 约 490 MiB，openQuarter_17 约 713 MiB。CUDA 上下文、CPU、I/O、进程内存与每秒批次数都可能限制并发。建议从 3/卡开始，观察 nvidia-smi、主机内存和总吞吐。若卡空闲且内存有余量，下次启动设 JOBS=4。若数据加载或共享内存报错用 WORKERS=0 JOBS=2。不要同时运行两个 GPU 启动器。

## 4　异常、恢复和旧版工具

```bash
r="$TF_HOME/runs"
tail -n 50 "$r/round26/all.log"
tail -n 30 "$r/round26/repair.log"
tail -n 30 "$r/round26/audits.log"
```

- 新模型的具体异常在 round26/smoke、val、test_id 或 test_ood 下各任务的 log.txt。冒烟失败先修复并重新执行 all。正式阶段中断用 bash scripts/start26.sh resume。resume 跳过冒烟，按任务检查代码、输入指纹、输出校验和，复用已完成任务，不完整目录改名保留，缺失任务从头运行。若尚未启动跨域阶段，验证完成后另执行 bash scripts/start26.sh replicate。已启动跨域时 resume 会继续两域。
- CPU 任一项失败可单独运行 bash scripts/audit26.sh support、bash scripts/audit26.sh discovery 或 bash scripts/audit26.sh conflict。最终打包要等审计完成。独立审计状态看 latest.json 的 audits。GPU 的 partial 只反映 GPU 与汇总完整性。
- 只重做 R25 报告可执行 python scripts/recover25.py 或 bash scripts/start25.sh pack，二选一。不会训练。历史任务依赖 V22–24 参照和权重，若旧文件已删，看 round25/latest.json 的 missing、missing_refs 和 report_error。不要通过改散列伪造完成。
- 候选文件不能给自己标注。独立标签缺失时用下列第一条指令，返回 unscored。若有独立标注，在命令中增加 --labels /实际路径/labels.ndjson。每行包含 scenario_id、track 和 acceptable，未知用 null，确认无解用 []，其余为可接受的 [lane_low,lane_high,ordinal] 列表。该工具只评估中心线候选。用 --out 可避免 shell 重定向预先清空旧文件。
- report15 只认 BASE 下一级的配置、成功标记和对应的 split__target.csv。它不能读取 round25。旧版本若 0 项完成，修复版会报告路径、提示查看日志并返回 2，不覆盖已有汇总。部分完成只比较共有种子。以下第二、三条用于查旧结果，非 V26 依赖。

```bash
r="$TF_HOME/runs"
python scripts/graph_report.py --candidates "$r/graph15/local_candidates.ndjson" --k 8 --out "$r/graph15/score.json"
find "$r" -maxdepth 3 -name done.json | head -40
python scripts/report15.py --base "$r/v15_screen"
```

若确认缺少 V15 第 9.1 节的三种子复验，且确实需要再做，可在新目录执行以下备用命令。与 V26 的 GPU 任务错开。历史 R7 已有这组对比，通常无需再跑。旧启动器的 GPUS 用空格分隔。

```bash
BASE="$TF_HOME/runs/oracle15_recheck" GPUS="0 1" JOBS_PER_GPU=3 SEEDS="17 29 43" \
  python scripts/next15.py oracle identity --replay --splits test_id,test_ood
python scripts/report15.py --base "$TF_HOME/runs/oracle15_recheck"
```

## 5　最终打包与上传

总脚本成功时已有包。若补跑、手动分路或中断后需要上传诊断，等所有写进程停止，再执行下面的单条打包命令。

```bash
TF_HOME=/data0/senzeyu2/TaskFlow-WM bash scripts/start26.sh pack
```

查看 /data0/senzeyu2/TaskFlow-WM/runs/round26/latest.json。只上传 folder 指向的最新目录内全部 R26-report-*.zip 和 R26-scenes-*.zip。分包可独立解压并做 CRC 回读，单包小于 16 MiB。若缺任务，依然会生成诊断包并返回非零；核对 complete/expected、missing、partial、audits 和 historical。验证阶段为 45/45，含复验为 99/99。不要上传原始 WOMD、.pt 或整个 runs。

离线复算当前附件时，将原始 R25 的 12 个压缩包放同一目录，执行 python scripts/recover25.py --offline /目录 --dest research/round16。若要重算 extra 和 compliance，解压全部 R25 包到同一空目录，再执行 python research/round16/extra.py /解压目录/round25/jobs。服务器 repair 读取真实历史对照，离线只比较包内试验。
