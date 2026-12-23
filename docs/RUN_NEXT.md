# V1.3 / V2c 前置实验操作单

配套报告为 docs/TaskFlow-WM-review.md，选型表为 decisions.csv。此包包含原项目副本和新模块，不含数据、权重和训练检查点。保留旧工程，在新目录解压并进入含 pyproject.toml 的目录，使用同一 Python 环境。所有命令均从该目录执行。已有数据可通过 DATA 或显式路径引用。不要把旧输出复制到新 base。

## 0　环境及验证

使用已安装 PyTorch 和 WOMD protobuf 的服务器环境。完整训练环境按原项目安装。只运行分析复算需 NumPy 和 pandas，合成 pointer 探针额外使用 SciPy。可在已装好依赖的环境里使用下列命令。

```bash
python -m pip install -e . --no-deps
python -m unittest discover -s tests -v
mkdir -p runs
nvidia-smi
```

如果采用独立新目录，可直接设置如下路径。把 OLD 换成服务器上原工程目录。单独运行环境变量不会覆盖当前 shell 中的旧设置，开始前建议清理无关的 BASE、MODES、OBJECTIVE。

```bash
OLD=/home/senzeyu2/code/TaskFlow-WM
export DATA="$OLD/data/womd_v11_matched"
unset BASE MODES OBJECTIVE
test -f "$DATA/manifest.json"
```

本次本地已执行 5 个 NumPy 测试、1 个模拟地图端到端测试和 5 个调度测试。所有 Python 编译和 shell 语法检查通过。原有 validation/ 是旧版的开发记录。当前执行器无 PyTorch、GPU、原始 WOMD 和检查点，新增 Torch 运行时、WOMD 读取与 CUDA 吞吐需在服务器验证。tests/test_torch_v13.py 检查通道因子、梯度、已知未来修改不影响输出及第一帧时钟。若出现错误保留原始日志。

## 1　先做两项低成本实验

### A. 直接用旧权重验证严格匹配的 Ego 波形

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/recheck_matched.sh "$OLD/runs/v12_exposure" runs/v13_matched_existing
```

默认串行复测 7 个已训模式，原始 toy 目录与 best.pt 都应存在。若仅遗失 synthetic toy，可用下列命令重建**到新目录**，再把脚本中的 toy 路径指向该目录。不要用结果 ZIP 代替权重。

```bash
python -m taskflow.synthetic --out runs/toy_rebuilt --train 16 --val 8 --test 64 --seed 17
```

对照检查 matched/shape_contrast 等价目录中的 response_shape_velocity_mae、first_follower_shape_mae、first_follower_zero_mae、parallel_shape_false_abs 与实际端点差。与历史 profile-suite 分开报告。相同动作初态用共用随机数，真值和模型各自检查配平。默认只用于原始的 8 槽 toy。

### B. 原始地图诊断

```bash
ROOT=/data0/senzeyu2/dataset/waymo_open_dataset_motion_v_1_3_1/uncompressed/scenario
OPENBLAS_NUM_THREADS=1 python scripts/probe_graph.py --root "$ROOT" --records 500 --seed 17 --out runs/graph500 --export
```

只读原始 training，复用原排序、布局和 512/64 agent crop。train、val、原来 withheld 的 junction 分开。先验证 500 条再视需要使用新的输出目录扩大。current、successor、broad 依次对应完整中心线 Top-1 不展开、Top-1 四跳、Top-3 四跳。保留 −5 至 65 m 的有向沿程距离，计算时不使用未来观测。拓扑来自 exit_lanes，未重建完整交通规则或多边形。相交点高度差 <2 m、交角正弦绝对值 >0.35，和旧算法同类近似。地图片段之间距离纳入路径长度，缺失连接不补猜。图探针仅做候选检索，不进入训练输入。

reference_retained / reference_hits 是同车道对且 2 m 内的参考交点曾被存下的比例。即使比率很高，也不能认定 true recall。导出文件 local_candidates.ndjson 仅供本地标注核验。默认不打包逐场景候选。独立盲标预选的场景和车辆，不能只标已有候选。每行给 scenario_id、track、stratum、acceptable。acceptable 是可接受的 [较小车道 ID,较大车道 ID,沿较小 ID 车道排序的交点序号] 列表，序号从 0 起。先独立标注交点和路径对再映射到全图序号，避免查看排序结果。空列表为确实无交叉，null 表示无法判断。示例仅说明格式。

```json
{"scenario_id":"mock","track":9,"stratum":"turn","acceptable":[[11,20,0]]}
```

```bash
python scripts/score_graph.py --candidates runs/graph500/local_candidates.ndjson --labels labels.ndjson --k 8 > runs/graph500/score.json
```

score_graph 统计场景宏平均、原始车对召回、候选负例和未知数。缺失正例按漏检，核对 missing_candidate_rows 后再解释负例。真值集若不含区域边界和角色，不能评估 IoU、角色或身份。不得把此参考检索当作论文真实资源识别分数。

## 2　第一轮 GPU 训练只填全自由范围下的身份 × 锚点

```bash
GPUS="0 1" JOBS_PER_GPU=5 WORKERS=2 SEEDS="17 29 43" nohup bash scripts/next_stage.sh free_binding > runs/v13_free_binding.log 2>&1 &
echo $!
```

任务共 15 个。前 10 个分配到两卡，余下排队。若显存、主机内存或 I/O 成为瓶颈，以全新 BASE 降到 4 或 2。默认不传 JOBS_PER_GPU 时为 4。旧启动器没有跨进程全局锁，同一组 GPU 同时只开一套训练队列。所有阶段固定训练 batch 8、12 epochs、1 s 训练、2 s 评估、4 样本。eval-seed 17 用于所有评估，训练种子变化与噪声变化分开。默认生成 matched 和标准 ±2 两套合成结果。请注意复测旧检查点也占 GPU，可先完成再启动本轮训练。

```bash
tail -n 25 runs/v13_free_binding.log
python -m json.tool runs/v13_free_binding/parallel_status.json
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,utilization.memory --format=csv -l 5
```

调度器报告 elapsed_s 包括 train、evaluate、reactive 的整条流程。全批吞吐按总完成作业除以最早开始到最晚结束的时间，另报含准备和比较的端到端耗时。先复用已有 4+3 经验，小批试到 5。比较 2/4/5 时任务列表、种子、数据和 batch 保持相同，避免把不同模式成本视为并发收益。GPU 利用低且主机忙时应优先查 mmap、worker 和 Python 循环。OOM 后用新目录和统一批量重做匹配对照。

每完成一阶段自动输出对应的 _results.zip。跨种子汇总示例在主进程完成后执行。scene_lo/hi 是对训练种子先取均值再按来源 bootstrap 的区间，seed_sd 单列。输出文件不能已存在。

```bash
B=runs/v13_free_binding
python scripts/summarize_seeds.py --base "$B" --candidate v2b_feature_persistent --baseline v2b_feature_refresh --out "$B/persistence.csv"
python scripts/summarize_seeds.py --base "$B" --candidate v2c_feature_bind_only --baseline v2b_feature_refresh --out "$B/identity.csv"
python scripts/summarize_seeds.py --base "$B" --candidate v2b_feature_persistent --baseline v2c_feature_bind_only --out "$B/anchor.csv"
python scripts/summarize_seeds.py --base "$B" --candidate v2b_feature_persistent --baseline v2c_feature_anchor_only --out "$B/identity_fixed_anchor.csv"
python scripts/collect_results.py --run "$B" --out runs/v13_free_binding_summary.zip --require-complete
```

这些新模式保持 V2b 的特征与 48 维接口，取消额外硬裁剪。Bind Only 固定初始车道与前车，在其坐标内更新数值。Anchor Only 更新 ID 但继承数值，属于故意的压力测试。全物理范围仍有原运动学限幅。额外评估 moving/slow 轨迹与速度、固定初始车头系纵横向绝对位置误差。车头系不一定与道路切向重合。

## 3　根据上一步结果分别启动，避免同时扩大实验量

以下是后续备选步骤，每次只选一条。每条成功后再决定是否进入下一条。调用前确认未设置不必要的 MODES 或 OBJECTIVE 覆盖。

```bash
# 3a 与 free_binding 中的 v11_resource Robust 成对核对同配置 Measurement
# 同时和保持 v11_resource 结构，仅替换初始非 Ego v/a/k 的版本比较
JOBS_PER_GPU=3 bash scripts/next_stage.sh control

# 3b 先跑一个训练种子，定位 Ego 自身通道和资源角色的贡献
SEEDS=17 JOBS_PER_GPU=4 bash scripts/next_stage.sh mechanism

# 3c 主分支稳定后才比较收缩残差
JOBS_PER_GPU=3 bash scripts/next_stage.sh residual
```

control 使用 measurement 损失，v13_velocity_init 只对初始非 Ego 过去 5 帧连续有效后缀做速度与航向回归。早期 GRU 历史保持原始。初态与积分诊断共用同一个 pre，后续评估仍对原始日志。不要同时改代理 NLL 权重或车道裁剪。跨阶段必须核对 manifest、batch、eval-seed、代码版本和 SID 后再用 taskflow.compare。

mechanism 内 v13_ego_only 只保留 Ego 自身显式暴露，v13_no_self 仅清自身，v13_mask 只保留角色和 gate 位，v13_generic 保留掩码与通用差分，v13_typed 保留掩码与角色数值，完整差分为 v13_no_self。所有模式仍有相同历史和注意力，通用差分沿用原 gate，该阶段识别的是额外数值项的贡献，无法阻断所有跨车传播。v13_both 是 v13_no_self 的冗余等价测试名，不加入训练列表。residual 增加零初始化、收缩的四个线性系数，控制均值受相同 gate 约束。若机制对照不成立，不将其作为最终论文机制。

## 4　复算本轮存档与 CPU 实验

research/round3/out 已包含统计及新探针结果。means.csv 为所有主要均值，paired.csv 为 3000 次按场景配对的区间，profiles.csv 为分波形记录，strata.csv 为事后分组，diagnostics.csv 为锚点与控制覆盖，history.csv 可查训练耗时及配置哈希。bounds_x_persist 表示 (Persistent − Refresh) − (Feature Persistent − Feature Refresh)，identity_x_anchor 表示 (Persistent − Bind Only) − (Anchor Only − Refresh)。strata 中 post_hoc 的 0/2 是开放/强制组，按刷新结果是否偏离初始 ID 分组，会受到模型本身影响，只做探索。paired.csv 中形如 A-B 的行是 A 减 B，交互项只解读 delta，不使用该行 pct。

```bash
python scripts/probe_matched.py
python -m taskflow.pointer_probe
python -m taskflow.v4_linear
```

要从原始结果重建统计，将上传的结果 ZIP 解压到 res，六个 *_results.zip 分别解压到 res/去掉_results.zip的目录名。再执行下列命令。复算脚本限定本轮 seed 17 和存档名称。对新阶段用 summarize_seeds.py。

```bash
OPENBLAS_NUM_THREADS=1 python research/round3/audit.py res recomputed
python research/round3/strata.py res recomputed
python research/round3/verify.py res recomputed
```

下轮建议带回新的阶段日志与结果 ZIP、graph.json、独立标注统计、旧检查点 matched 结果、并发测试峰值及耗时。不需要提供原始记录、逐场景地图候选或私有模型权重。针对新数据集的结果请说明是否改变了训练路口分布。
