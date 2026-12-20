# TaskFlow-WM v0.3：方法冻结与决策记录

## 1. 研究定位

保留原题目。Abstract/Introduction 明确提出“学习具有时间持续性的、资源关联的阶段目标，从驾驶日志学习可复用的响应机制”。核心不是证明直接运动模型无法隐式建模目标，而是检验这种结构是否提高响应预测、数据效率和跨场景迁移。三项贡献依次是资源关联持久任务、共享上下文的混合响应、支持域内可观测响应学习；第三项只有实际主模型响应提升才成立。不要将首次发现任务、首次动态目标、首次反应式 world model 作为 claim。正文用研究设计而非已完成效果措辞，真实结果后续由作者填写。

IGP2（2002.02277v3, Sec. III-A–G）：手工 maneuver applicability/termination、macro-action 连接，拓扑启发式生成候选目标，包含由当前交通动态加入的 stopping goal；按贝叶斯 p(G|history)∝L(history|G)p(G)，A* 搜索 macro actions、速度平滑、最优轨迹与遵循已观察轨迹的 reward gap 构成似然；MCTS 用目标分布规划。目标集合、动态目标和动作持续性并非我方首创。区别是用日志与变分表示学习资源身份、谓词结构、birth anchor 与连续参数，预测执行调整和结束事件，不需要规定 lane-change/yield 等语义 maneuver 序列，也不依赖近似理性 reward-gap 推理。它的显式规划优点不能忽略。

TrafficBots V1.5：relative pose attention + destination/personality CVAE、scheduled teacher forcing，作为主要同架构参考；GUMP/SMART 为 autoregressive token 强基准，VBD 用 behavior prior/goal guidance 与扩散生成，ReactSim-Bench 也评估这些基线；World4Drive 主要针对 Ego 意图条件物理潜在规划。CompILE/LOVE 说明无监督变长分段不是首创。创新必须用容量和信息匹配消融支持。

## 2. 逐项冻结（正文/附录对照）

| 关注点 | v0.3 决定 | 位置 |
|---|---|---|
| Resource Ω+C+χ | 采用几何网络双层：计算 lane/gap/conflict；网络 pointer 识别资源角色；null 有有限局部目标和未知标记。不是完整交通本体 | 正文 3.1 / A.1 |
| Goal & constraints | 谓词用签名距离、速度/航向范围、间隙前后车距离、zone 进入/离开、时间窗；硬控制范围与软偏好/碰撞/规则评价分离 | A.2 |
| Task Core / anchor | core 固定 ID+谓词+reach/maintain；birth anchor 的外层目标和 deadline 固定；执行目标的内层区间被包含于外层；资源几何实时变化 | A.2 |
| Progress | d_G、age、V、s_sat；维护 dwell 记忆。接近程度非单调，remain duration 从生存概率导出 | A.3/C.3–4 |
| Feasibility | 保留 violation cost，有限 primitive 搜索不是 reachability margin；不计算未知未来任务；只在 reset 评估具体候选 successor | A.3/C.3 |
| Exposure | 固定数值变换：相同可见起点下 recent-motion extrapolation 与 CV reference 预测的 gap/arrival/closing/occupancy/ΔV；网络学习系数而不是造几何 | B.2 |
| Raw Action | 小容量 history basis 兼顾加速度曲率、变化率、短窗统计，能区分可见不同历史，不保证识别任意等表面结果的不同私有动作 | B.2 |
| Input timing | H_t 只含已发生动作至 t-1；A_t 在 [t,t+1] 积分；边界 t+1 才可基于新可见信息更新事件；更长延迟所有行为路径都同步限制 | B.1 |
| Intra-task | 对无界坐标 ξ 的更新使用均值回归+网络漂移和有界方差；η 确定变换到 birth envelope。固定 K，网络预测 b,W,Σ；均值回归不保证所有状态稳定，但区间构造严格有界 | C.1 |
| Inter-task | Continue=0 是生存；Complete=1 和 Interrupt=2 才竞争。达到窗口末端禁止无限续期，维护类可以长期持续；censoring 不是结束 | C.3 |
| Hybrid coupling | shared trunk / exposure → adapter & preliminary event context；adapter→control→integrate→boundary event→reset。不是两个独立头，也不应先提交结束事件再判断已完成 | C.1–4 |
| Reset | 16 个 full core 初筛、3–4 个 detailed + null；seed 代价加权 softmax，再采样 anchor，并对实际样本计兼容 loss；posterior 同 mask | C.3 |
| Control | 固定 lookahead/pure pursuit 与 speed/clearance feedback；受限 Gaussian logits residual；同步积分、停车/重启、横向加速度校验；不声称无碰撞 | C.2 |
| Posterior/filter | 两者共享空间表示和任务接口，离线用双向时序、在线用 causal mask；离线读全多车日志不是仅 ego；在线不输入 ego 下一 phase，候选动作交给 kernel rollout | D.1 |
| ELBO | 随机变量密度+非 ego 观测发射，物理积分确定；递归 proposal 的生成支持完全相同；不重复 event NLL；弱几何初始化不等同标签 | D.2–3 |
| Response / transfer | R-style observable conditional mean；局部 Q 投影，原始可行动作方向通过 basis Jacobian 检查共同支持；三重权重兼容/支持/可信度 | E.1–2 |
| 主模型耦合 | 辅助与 WM 的断点是估计对象、梯度路径不匹配，不是非 ego policy 缺失。自然 continuation 需单独拟合 ego behavior policy；一致性监督 rollout 均值而非伪造潜任务标签 | E.3 |
| Compute | 低频 V 缓存 + 变化触发，候选筛选；primitive solver 初版独立，蒸馏仅在剖析表明必要时引入 | F.2 |

### 关键数学理由

1. 令 scalar anchor outer interval [m0-w0,m0+w0]，固定 inner width w1≤w0，m_exec=m0+(w0-w1)tanh(ξ)。则执行区间严格包含在 birth envelope 内。gap geometry 随前后车移动并不改变相对目标身份。完整任务语义允许新 episode，同一 core 的完成后续期与 interrupt 明确区别。该约束不能保证学出人类真实意图：仍需检查 null/over-wide goal/decoder bypass。
2. 对 ξ'=(I-KΔ)ξ+Δf+√ΔΣ^(1/2)ε，给定条件下 KΔ∈(0,1] 使线性回归部分收缩；f、Σ 受限制时能够缓解漂移；真正的路径有界性由 tanh/sigmoid 和外层 anchor 给出，而非 Gaussian。对隐藏状态监控饱和。第一版不引入难以计算密度的裁剪/拒绝采样。
3. p0=exp(-ΔΛ)，pj=(1-p0)λj/Λ，和为 1，后置边界上下文使它是离散事件分布，不是连续时间 intensity theorem。deadline 条件下重新归一化。采样事件后 x_{t+1} 原样继承。
4. 资源局部表示在统一变换下可实现平移旋转不变；跨环境共享需要资源角色、相似几何/规则、联合动作支持、不确定度。不存在自动场景完全解耦的保证。
5. Q=Cov(Φ|C)；WQ=Cov(Y,Φ|C)；Q 低秩只识别有数据变化的方向，弱方向不估计而非声称零响应。特征子空间通过 JΦ d 检查原始动作方向；端点还需可行且有密度支持。Do not confuse Φ(A) mean with Φ(E[A])。
6. 可见 exposure 不是 post-treatment confounder adjustment。独立响应估计用 s 时刻 action 与 C^-、agent-only Y（固定 action 前坐标）；在多步自然 continuation 下训练 ego behavior model，不能把日志未来全部传给 agent。有限差分只用于观测响应诊断；训练对离散事件需 score-function 或局部枚举，或明确使用有偏 ST warm-up。即使正交条件矩成立，不保证未观测混杂消失。

## 3. 五个创新命题的理论保证与可证伪性

- 与什么资源关联：canonical ID + pointer + registry；可保证“模型引用的是哪个候选”，不能保证真实意图。资源 swap、遮挡和分裂测试。
- 什么目标保持：core/anchor 在 Continue 精确复制，inner set containment；终止谓词覆盖、目标范围、duration、null rate。
- 连续执行如何调整：条件 Gaussian、界内变换、nominal controller，生成物理运动。控制残差有界，task usage、oracle-vs-filter、同 core 动作差异。
- 哪些条件导致结束：可见资源变化、任务进度和 attained state 共同决定 normalized distribution；事件不是人工标签，检查 proxy calibration 和独立模拟器的已知事件。
- 能否跨场景：方向对齐先限定支持，与共享模型、环境分支、无对齐比较；held-out layout response error 与 coverage。理论只给结构保证，实际效果是研究假设。

## 4. 三个优先 Pilot 与 V0–V4

先做数据/单元测试及 V0，资源 pilot 在 V1，persistent task pilot 在 V2，以 V3 的 hybrid pilot 为 go/no-go；只有这些通过再开展 V4。V2 可以用固定分段/弱几何初始化作为 warm-up；不是最终 variable-length model。

- V0：同输入 direct stochastic controls + integration；先一跳再 1–2 s 滚动。
- V1：资源 registry + exposure，matched global/agent-relative baseline，held-out layout；同时做真实数据 action support 探查。
- V2：posterior/filter、anchor/goal/adapter、bounded controller；检查任务退化与未来泄漏。
- V3：events/reset/compatibility，联合 ELBO，渐进 8 s。加入独立仿真 paired seeds，验证真实响应分支；不使用反事实训练标签。
- V4：3–5 folds nuisance/context, support estimator, response transfer，测试 natural continuation calibration，才加入 consistency。第三项贡献不能只展示辅助 head 提升。

第一版数据 WOMD（10Hz，1s/8s），Waymax 可控仿真但 IDM 无法充分验证 task switching；WOSAC realism 和独立 reactive metrics 同时报。ReactSim-Bench nuPlan 另适配。数据按 source scenario 隔离，site/layout holdout 不编造地理 metadata。

Donaghy 2612.11367 Sec.3：同状态同噪声 N(reference), F(alternative active decisions), Z(alternative frozen reference decisions)；T=F−N, D=Z−N, R=F−Z。冻结决策不是冻结物理轨迹；相对 gap 的直接效应与主动反应不同。适合作为独立 simulator 的 paired-effect 评估。ReactSim-Bench Sec.3–4：偏离日志、可避交互压力和运动学可行三个筛选条件；agent-AV (fault rule) collision/risky TTC、agent-agent collision、offroad/driving-direction、kinematic infeasibility；这些是反应合理性指标，不是现实未观测反事实数据。

主要指标：paired agent-only response mean contrast error, magnitude/direction, proper score/coverage, entry/exit time survival/Brier、passing order、no early response。事实 ADE/FDE（相同 sample budget）、WOSAC，task usage 等诊断，跨场景 response error & coverage。规划用同一候选策略和 cost，独立环境中评价 regret、rank correlation、进度、碰撞、TTC、舒适性、p50/p95 latency；不主张真实道路安全保证。第一篇不做第二篇的增量计算。

## 5. 下一轮需要上传的源码（无需全部一次上传）

优先：
1. TrafficBots V1.5 https://github.com/zhejz/TrafficBotsV1.5 — 数据预处理、HPTR encoder、CVAE、closed-loop training/evaluation，环境配置及 README/Licence。最合适 backbone。
2. Realistic but Not Reactive https://github.com/gensyn-ai/realistic-not-reactive — 三分支 frozen decisions 实验、交通生成环境及评估；不能仅基于 taskflow 同源模拟器。
3. CompILE https://github.com/tkipf/compile — PyTorch toy sequence segmentation，用于 posterior/boundary 参考而非驾驶模型直接复制；LOVE https://github.com/yidingjiang/love 可作为可选。
4. Waymax https://github.com/waymo-research/waymax — dataset adapter、scenario simulator、metrics/IDM。
5. SMART https://github.com/rainmaker22/SMART — strong NTP baseline；先获取配置、评估和数据接口，可不立即复现训练。
6. ReactSim-Bench https://github.com/Thinklab-SJTU/ReactSim-Bench — benchmark、nuPlan split、metric interface；若第一阶段 WOMD 可延后。
7. IGP2 https://github.com/uoe-agents/IGP2 — 仅作为 goal generation、macro action、planner 和逆向规划对照，非主骨架。
GUMP https://github.com/HorizonRobotics/GUMP 与 World4Drive https://github.com/ucaszyp/World4Drive 可选；不需要视频/BEV 感知模型代码。保留 commit/tag/依赖、许可证、训练配置和小样例格式；大模型 checkpoint/原始驾驶数据先不传，下一轮根据硬件和已预处理数据讨论。

## 6. 本轮边界

正文与 appendix 是内部英文研究写作参考，未提供 empirical table、未完成训练或代码实现。所有超参数为起点。原 toy scripts 仅验证旧版公式，不代表新 anchor、registry、时序、支持方向或完整模型得到验证。需增加单元测试再进入代码。IJCAI 2027 官网允许 AI 辅助研究和润色作者自写文本，不允许 AI 生成初始投稿正文；最终作者必须独立完成实际投稿文本并按规则披露。 
