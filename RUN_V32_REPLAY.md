# V32 重放修复与实验判读

适用于原 V32 已完成 40/42、缺少 val/replay/17 和 val/replay/43 的情况。服务器上的原始数据、索引、round29、round30、round31、round32 目录必须保留。补丁只改代码和说明，不携带模型权重。已有结果是否可复用以实际校验为准。

## 1　直接补跑

把补丁放在仓库上一级。已使用完整修复版源码时跳过两条 git apply 命令。请沿用上次训练环境、TF_HOME、TRAIN_BATCH 和 PROBE_BATCH。下面使用 V32 的默认值。

```bash
cd /home/senzeyu2/code/TaskFlow-WM
git apply --check ../TaskFlow-V32-replay-fix.patch
git apply ../TaskFlow-V32-replay-fix.patch
export TF_HOME=/data0/senzeyu2/TaskFlow-WM
export GPUS=0,1 JOBS=1 WORKERS=1 TRAIN_BATCH=32 PROBE_BATCH=12
TF32_DIAG_OLD=1 bash scripts/start32.sh resume
cat "$TF_HOME/runs/round32/latest.json"
```

- resume 只调度未通过校验的验证重放。其余 39 项中任一项不兼容就停止并列出，不会启动训练。若旧 29 有效，预计只看到 17、43 被启动。单卡改成 GPUS=0。JOBS 为每卡并发上限，仍支持 1 到 8。恢复完整候选轴会增加计算量，首次建议每卡一个进程。
- 要让三个种子的干预均由同一实现生成，建议正式分析前执行下条命令。也可直接用它替代上面的 resume，一次跑完三颗种子。如果已经执行 resume，它只升级剩下的旧版 29。旧作业目录和旧日志改名保存在原位置，带 .archive. 时间戳。中断后重复同一命令。断点粒度为作业，未完成的种子从首批重新评估。
- 若只需补缺并保留 40 项，停在 resume 即可。新版 all 仍会重做其他无效作业，补缺时无需调用它。不要删除 done.json 或直接修改其中的指纹。

```bash
TF32_DIAG_OLD=1 bash scripts/start32.sh replay
```

成功标志为 complete 42 of 42、missing []、errors []。如果已请求跨域阶段，分母会相应增加。上述命令都自动打包。latest.json 中的 folder 指向新目录，其下 R32-report-*.zip 存报告，R32-scenes-*.zip 存场景表。再次生成报告可执行 bash scripts/start32.sh pack。

兼容策略限定在 tf32/compat.json 中的原始与修复版完整源码哈希之间。旧结果还要匹配种子、阶段、分支、来源权重及元数据、索引、批大小、产物清单和文件摘要。旧 replay 还须有有限且在阈值内的 fidelity。不会将任意未知版本视为兼容。若有额外本地代码修改、换行差异或批大小不同，先核对原工作树和配置。不要改白名单。通过 Git 同步时要包含新增的 JSON、诊断模块、测试和本说明。

## 2　故障证据与核查

原 tf32/metrics.py 对每批的同一采样库做两次独立比较。both 应恢复原 Hybrid，none 应恢复出生后冻结的 noReset。误差是完整状态轨迹在批次、样本、车辆、时间、六个状态维度及两条对照上的最大绝对偏差。状态包含 x、y、航向、速度、加速度、曲率，量纲不同。检查在剔除 92 个选轮场景之前执行，并包含所有车辆槽位。0.0280763 不能直接换算成 28 mm 路径误差。

tf28/model.py 中 Hybrid 的 Kernel28 计算旧槽和全部新候选，默认 1+7 个槽，再以 one-hot 方式归约。旧版 tf32/replay.py 只保留被选中的一个槽来计算 seed、搜索和 encode。即使数学形式相同，矩阵形状和归约路径改变也会造成舍入差异。搜索的 argmin、J<0.25、地图匹配及逐步反馈会放大某些微扰。这是可检验的主要嫌疑，原日志不足以证明发生了哪次离散跳变。

修复版沿用完整候选轴和归约，保留事件发生时刻及资源元组。保留参考时走旧槽，刷新时走新槽，同资源刷新也按新槽计算。若干预后候选中没有该元组，将强制元组放入新槽重新搜索。各分支均从自身的模拟状态重算几何、参考和控制。事件带没有未来真值、连续轨迹或缓存控制。没有把基准轨迹直接填回 none 或 both。原阈值 1e-3 保留，非有限值也会失败。

打开 TF32_DIAG_OLD=1 会在新启动的重放作业中额外执行原版两个对照。仅供诊断，不参与计分，不强制重复有效缓存。结果见报告包 replay_fidelity.csv 与各作业 done.json。

| 字段 | 含义 |
|---|---|
| implementation | full 为修复版，legacy 为原版通过检查的缓存 |
| maximum、none、both | 用于接受结果的总体和分支最大误差，旧缓存只有总体值 |
| diagnostic_old_none、diagnostic_old_both | 同权重、同数据、同事件、同噪声下的原版对照，为空表示未运行 |
| fidelity_checks | 各修复版分支核查批数，六个状态维度的最大误差 |
| legacy_diagnostic | 旧版各对照的最大值、对应批次和超限批数 |

旧版超限、修复版通过，支持误差来自重放实现差异。若两版都通过，原服务器故障尚未复现。若修复版超限，作业失败，不生成有效结果。查看 logs/val_replay_17.log 与 logs/val_replay_43.log。first_bad_step 为该批首次越界步，worst_step、key、draw、actor、state 定位最大偏差，步号从 1 开始，其余索引从 0 开始。monitor 表示最坏场景是否在选轮集合。带 DIAGNOSTIC ONLY 的旧版告警和正式失败分开解释。

## 3　怎样检验最后一轮的假说

论文在 OOD 上报告 O→O 对 Hybrid 相对连续模型的 5.838 mm 净损失贡献 5.658 mm。它是按场景加权的差值贡献，不能解释成 96.9% 的车辆存在错误。O→O 只约束两个端点，不能直接当作无交互驾驶。先检查验证集，按预先指定的方向复核 ID 和 OOD。

| 研究问题 | 读取方式 |
|---|---|
| 参考或局部记忆是否主导更新收益 | paired.csv 中 local−none、refresh−none、both−refresh、both−local。interaction = both−local−refresh+none。对 path 等损失，负交互表示合用的改善超过两项单独改善之和 |
| 资源重绑与重估参考能否分开 | 看 role−none、anchor−none、refresh−role、refresh−anchor。anchor 在保留的资源上重估参考，结果依赖该条件 |
| 同步重置是否有害 | keepGRU−both 与 keepXi−both，负路径差提示保留对应状态有益。center−both 检验名义速度回拉，noExec−both 检验执行差量调制。这两项作用于全程 |
| O→O 是否解释总损失 | path_contributions.csv 按所有场景等权，每个场景内按该组车辆占比加权。OO、AA、entry、ab、lost、other 六组贡献之和应复原 all 的配对路径差。单位 m，乘 1000 得 mm。paired.csv 各组是有该组的场景均值，不能直接相加 |
| 是否只是缩小轨迹多样性 | 结合 OO、AA、tight 与 all 的 path、late、speed_sd、jerk。speed_sd 描述终速离散度，单独升降均不足以判断优劣 |
| 持续约束是否需要旧车记忆 | continuity.csv 中先看 clean_start 的 continuous_through，再看 persist_risk5 和 stays_empty5 的 continuous_plus5。比较 soft 与 instant 及同权重 soft:instant。严格持续为空的分母排除中途角色回归与未知 |
| 连续主干上的资源更新是否值得保留 | 先看 soft 对 latent、cv，再看 dense 对 plain、soft 对 dense、fixed、scalar、switch 对 soft。对照 soft:cv、soft:fixed、soft:blind、soft:product 与对应重训分支，区分即时敏感性与重训适应。product 只拆开瓶颈统计中的配对 |

先看 levels.csv 的 invalid。它衡量搜索判断绑定不可用的样本步占比，不覆盖所有候选生成限制和行为可行性。固定事件带只能解释同一冻结模型内部的干预，不能证明线上可选性、驾驶意图或闭环规划收益。风险代价与近距 Brier 按 risk 场景读取。配对区间先对三颗种子求均值，再按场景重采样 2000 次。多项消融按探索性结果解释。

主试验沿用 gates.csv 的 guard 且 (path_win 或 cost_win)。路径改善至少 0.5% 或近距代价误差改善至少 2%，对应 95% 区间上端小于 0，至少两颗种子改善。路径恶化上界不得超过 0.5%，近距 Brier 恶化上界不得超过 0.001。未过门槛时保留负结果。确认决策价值另需共同支持动作和独立参考代价。

## 4　跨域复核与测试

原 confirm 只评估 latent 和 10 个适配器，不含 Hybrid 机制重放。若验证结果支持跨域复核，先完成统一版本的 replay，然后依次执行下面两条。confirm 累计 108 项。replay_domains 另加两域各三颗种子的冻结重放，累计 114 项。不重新训练。两域历史上用于研发，按复核证据解释。

```bash
bash scripts/start32.sh confirm
bash scripts/start32.sh replay_domains
```

可选合成测试使用隔离临时目录。第一条覆盖两条基准、强制事件、错误事件带、非有限值与模拟续跑。第二条覆盖原 V32 训练、干预、报告和部分打包。GPU 上可在第一条末尾加 --cuda。

```bash
PYTHONPATH=. python tests/test_replay32_fix.py
PYTHONPATH=. TF32_DIAG_OLD=1 python tests/test_round32.py
```
