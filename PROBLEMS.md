# 当前问题与进展（2027-01-01 快照）

> **一句话**：固定 128 种子（`T = 845230–845357`）上，11 个非 hand-3 格已经做到 **92.2%–100%**；但真正留出的 `D+E`（256 个新种子）平均只有 **45.8%**，单格最高 **78.9%**（base:hand-5）。把“前两条”放宽（多 loop/分段 + 少量状态反馈）后的 oracle 上限很高（hand-4 59%–81%、hand-5 90.6%），但目前还没有能兑现这个上限的在线选择器/闭环控制器；同时发现**固定 seed 会同时冻结初始状态和观测噪声**，`_FINE_PHASE` 的高分很大程度是在记忆“初始状态 + 噪声实现”的指纹。  
> 详细实验记录见 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) §10–§16；方法论文档见 [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)；本文件只回答：**现在到哪了、卡在哪、下一步怎么走**。

---

## 1. 任务与评测口径

- **任务**：Unitree Dex5-S 22-DoF 右手 + 笔，MuJoCo 3.15.0 CPU；一次落笔 60 s = 12000 物理步（5 ms）= 3000 控制 tick（50 Hz）。策略输出 3000×22 的关节目标角序列（原策略族是一个 8 姿势循环，每姿势 `hold` 个 tick）。
- **通过规则**：触到笔 + 60 s 内不触地 + 有效净圈 ≥ 10；有效圈数 = 每 5 ms 笔轴叉积 z 分量累加取绝对值 ÷ 2π，首次触地冻结。求解器告警算失败。
- **观测（原始 TASK）**：仅释放瞬间一次带噪相机读数，6 个 float：掌系笔心位置 `0.25·tanh(4p)`（±8 mm 偏移 + ±2 mm 噪声）+ 笔轴单位方向（绕两随机轴 ±0.05 / ±0.015 rad 扰动）。
- **“前两条”放宽（用户批准试验）**：
  1. 执行期可读若干次笔状态（笔轴/笔心/接触，可带噪），策略可按状态在预存 loop/相位/hold 间切换或小幅修正；
  2. 每格允许 2–8 个候选 loop/分段程序（catch loop + spin loop、不同 hold/姿势表/相位/增益），按初始 eye/反馈选择。
- **种子划分**：
  - `T`：845230–845357（官方 128，原训练集）；
  - `A/B/C`：845358–845485 / 845486–845613 / 845614–845741（选择集，共 384）；
  - `D/E`：845742–845869 / 845870–845997（留出测试，共 256）；
  - `F`：845998–846125（备用第二测试段，未使用）。
- **“80%”目前有两种口径，尚未最终确认**：
  - **A. 已知目标集 + 允许 per-drop 事后调参**：生成器可逐 seed 试候选并把选择编码进脚本（如 `_FINE_PHASE`）。官方 128 已达成；D/E 若也算目标集可继续调，但**不是未见泛化**。
  - **B. 严格未见留出**：D/E 只用于最终测试，生成阶段只能用 T/A/B/C 的信息；若还要求**噪声重采样**（固定初始状态、重新抽 camera noise），难度更高。这是本文档默认讨论的“泛化 80%”。

---

## 2. 当前数据总览

### 2.1 官方固定 128（T）——已达成 92%–100%

| 笔型行 | hand-1 | hand-2 | hand-3 | hand-4 | hand-5 |
|---|---:|---:|---:|---:|---:|
| base（16 mm） | 123 96.1% | 126 98.4% | 0 | 118 92.2% | 127 99.2% |
| thick-base（17.6 mm） | 123 96.1% | 126 98.4% | 0 | 123 96.1% | 127 99.2% |
| thick-adj | 124 96.9% | 128 100% | 0 | 120 93.8% | 128 100% |

- 来源：`data/robustness.json` / `data/summary.json` / `runtime/policies/365b-*.py`。
- **注意**：高通过率主要靠 `_FINE_PHASE`（124 个非空细桶 / 128 种子，相当于按 eye 高度指纹做近乎逐种子的起始相位校准）；它是高分辨率记忆，**不是新种子上的期望成功率**。
- `hand-3` 三格仍 **0/128**，诊断是 `gait-mismatch`；本仓库未解决（见 EXPERIMENTS §10）。

### 2.2 留出 `D+E`（256 新种子）——平均 45.8%，远未到 80%

来源：`data/generalized.json`（v1，A+B+C 选 hold，无 `_FINE_PHASE`）+ `data/meta-loop-generalize.json`（base:hand-5 的 `hold_bucket` 版本）。

| 笔型行 | hand-1 | hand-2 | hand-4 | hand-5 |
|---|---:|---:|---:|---:|
| base | — | 123/256 48.0% | 40/256 15.6% | **202/256 78.9%** |
| thick-base | 96/256 37.5% | 112/256 43.8% | 69/256 27.0% | 171/256 66.8% |
| thick-adj | 119/256 46.5% | 150/256 58.6% | 33/256 12.9% | 176/256 68.8% |

- 11 格合计 **1291/2816 = 45.8%**；hand-3 三格 0。
- 粗粒度基线（选 hold 前）平均 40.3%（1134/2816）；A+B+C 重选 hold 后 45.7%（v1）；meta 的 per-bucket hold 把 base:hand-5 从 198→202/256（77.3%→78.9%），A+B+C 80.5%（309/384），五集合计 79.8%。
- **80% 算术约束**：3 个 hand-4 格当前平均 18.5%，其余 8 格平均 56.1%。若 hand-4 保持 18.5%，即使其余 8 格全 100%，总平均也只有 77.8%；若 hand-4 到 60%，其余 8 格需平均 ~87.5%；若 hand-4 到 70%，其余需 ~83.8%。所以 hand-4 不解决，80% 不可能。

### 2.3 候选上限（oracle，per-seed 事后从偏移里挑一个）

对 `runtime/policies/generalized` 粗粒度脚本，枚举全局相位偏移 `phase += δ mod 48`：

| 格 | 留出样本 | 偏移数 | 各偏移通过 | 并集（任一偏移过） |
|---|---|---:|---|---:|
| base:hand-4 | 64（D[:32]+E[:32]） | 8（0,6,…,42） | 10,7,14,14,12,10,7,1 | **44/64 68.8%** |
| base:hand-4 | 32（D[:16]+E[:16]） | 16（步长 3） | 5,4,5,6,7,6,7,2,7,4,4,3,4,3,1,1 | **26/32 81.2%** |
| thick-adj:hand-4 | 32 | 8 | 2,4,7,4,4,4,3,4 | **19/32 59.4%** |
| base:hand-5 | 32 | 8 | 20,15,8,1,0,0,6,3 | **29/32 90.6%** |

- 说明：oracle 是“每个 seed 事后挑一个能过的偏移”，**不是可部署策略**；它只说明候选族里的确存在很大空间（hand-5 91%、base hand-4 16 偏移 81%）。
- thick-adj hand-4 的 8 偏移并集只有 59.4%，提示候选族可能还要扩（不同 hold、catch/spin 分段、幅度/增益、按桶偏移）。

### 2.4 “前两条”放宽的初步结果

| 试验 | 结果 | 判断 |
|---|---|---|
| 风险阈值触发切相位（tilt>0.30/0.45/0.60，dwell 10/25） | base h4 5/32→0–5/32；base h5 21/32→18–21/32 | 不如不加；误伤成功盘面，且触发太晚 |
| 小步进相位修正 `nudge`（±2/4/6 tick） | base h4 5/32→3–5/32；base h5 21/32→21/32 | 不如不加/持平 |
| 0.3 s 单次状态→偏移选择（单特征阈值规则；选择 24 seeds） | 选择 8/24，留出 3/24（baseline 3/24；oracle 并集 10/24） | 上限在，但阈值规则过拟合 |
| 0.3 s 选择 + kNN，更多观测（选择 96 / 留出 64；9 偏移） | baseline 10/64；oracle 31/64；eye 10/64、true_eye 10/64、avg4 12/64、avg16 9/64、早期轨迹 11/64、eye+traj 11/64 | 初始观测去噪/早期轨迹都未显著超过 baseline；选择器选不准 |
| **选择集上选全局相位偏移**（base h4，δ=12/18） | 选择样本 48：4→11/48；留出样本 48：**5→12/48（+14.6 pp）** | **唯一正收益**；48 种子样本，全量 D+E 复核未完成 |
| `feedback_lab.py` 基线核对 | 与开环 `EvalPool` 在 16 种子上逐 seed 一致（通过数、turns 相同） | 评测框架可信 |

---

## 3. 当前问题（按优先级）

### P0-1 目标口径未定：specialist 还是严格未见？
- 用户已明确“生成器允许拿到 per-seed 事后信息”；但 D/E 是当**目标集**（可 per-seed 调参）还是**未见留出**（只能用 T/A/B/C 训练）尚未最终拍板。
- 口径 A（已知目标集 + per-drop 事后选择）：已有 T 的 92–100%；D/E 若允许同样调参，大概率也能到 80%+；这是可交付的 specialist，但不是泛化。
- 口径 B（严格未见 + 噪声重采样）：当前远未达到 80%；需要新的闭环控制器/选择器，且不保证成功。
- 需要用户确认；在确认前，本文档按 B 讨论，并把 A 作为对照。

### P0-2 固定 seed 把初始状态和观测噪声一起冻结
- `simulate.drop(seed)` 用同一个 RNG 抽初始位姿 + 相机噪声；同一 seed 的 `eye` 是固定带噪样本。
- `_FINE_PHASE` 的 124 细桶/128 seeds 实质是“初始状态 + 噪声实现”指纹查表；换 seed（D/E）就失效：T 的 92–100% 对应留出只有 ~41.5%（11 格平均，EXPERIMENTS §12）。
- 目前**没有 noise-resampled 评测**：固定初始状态、重采样相机噪声，才能测真正的降噪/噪声鲁棒性；`runtime/feedback_lab.py` 的反馈观测目前还是**无噪真实 qpos**。
- 这也解释了 fine-phase 不是“降噪”，而是“记住了噪声样本”。

### P0-3 缺少可用的在线选择器/闭环控制器
- 从初始 eye/真实初始状态/早期轨迹到“哪个相位偏移能过”的映射，用 kNN 在 96 个选择种子上训练、64 个留出上测试：10–12/64，baseline 10/64，oracle 31/64；即使给无噪 `true_eye` 或 avg16 去噪也无改善。
- 早期轨迹（0.1/0.2/0.3 s 三次观测）只到 11/64（+1，噪声范围内）。
- 朴素反馈（阈值切相位、nudge）会打断成功盘面；0.3 s 一次性分类又受信息/映射限制。
- 结论：**当前瓶颈不是初始读数噪声，而是选择/控制策略本身**；需要执行中的连续闭环控制（PLL/连续相位锁定、小步修正、幅度-hold 调制、分段 catch→spin），或更丰富的执行期观测 + 学习控制器。

### P0-4 hand-4 是三格硬瓶颈，候选族可能不够
- 80% 平均需要 hand-4 约 60–70%（取决于其余 8 格，见 §2.2 算术）；当前三格 12.9%–27.0%。
- base hand-4 的 16 偏移 oracle 并集 81.2%，但 thick-adj hand-4 的 8 偏移只有 59.4%；说明至少 thick-adj 可能需要更多候选（不同 hold、分段 catch/spin、幅度/增益、按桶偏移），先盘清候选上限再训练选择器。
- hand-3（0/128）未解决，不在 11 格平均内，但若“全部手型”目标则仍是 P1。

### P1-1 唯一正收益（`phase_global`）还没固化
- base hand-4 在 48 种子选择样本上选 δ=12/18，留出样本 5→12/48（+14.6 pp）；但只跑了 48 种子，全量 D+E 复核因当时机器慢（512 rollout >5 min）中止；也还没作为 `meta_loop.py` 的算子接入，没有推广到全部 11 格。
- 需要：`phase_global` 算子（小样本筛选 + top2 全量确认），跑 11 格；并测 16 偏移/按桶偏移。

### P1-2 分段 catch+spin / 多 loop 表还没真正测
- 目前只测了“同一 loop 的相位偏移切换”；没有测“catch 用 loop A（不同 hold/姿势表/幅度）、spin 用 loop B”的分段程序；`feedback_lab.py` 已支持 `segmented`，但未做系统搜索。
- 这是低成本、无需反馈的候选族扩展，应该先于复杂闭环做上限盘点。

### P1-3 评测与数据口径需要分层
- CPU MuJoCo 对低通过率 hand-4 很慢：全量 256 seeds × 9 候选 ≈ 2304 rollout，逐候选全量确认成本高；应采用“小样本筛选（≤48 seeds）→ top 候选全量确认（256 seeds）→ 严格 D/E/F 留出”的分层流程，避免在 48 种子上过拟合/误判。
- `feedback_lab.py` 需要加噪声模型（反馈读数带噪、N 次平均）、初始状态与噪声解耦、每 seed 多噪声实现评测。

### P2 其它
- 原任务官方 1,024 次独立落笔是 GPU MuJoCo Warp 评测；本仓库 CPU 结果与论文视频在接触求解上有微小差异，边缘 seed 可能翻转（README 限制）。
- `data/summary.json` 等是固定 128 种子的缓存结果；`docs/experiments` 里保留了 225 个日志/探针文件，供追溯。

---

## 4. 下一步计划（带 go/no-go）

**阶段 0：口径与噪声评测（约 0.5 天）**
- 确认目标口径（A/B/C）。
- 把 `drop(seed)` 拆成 `初始状态 s` 与 `观测噪声 ε`：固定 s、重采样 ε；反馈观测加同量级噪声；支持读 N 次取平均。
- 所有数字分三栏报告：已知集 specialist / 未见 state / 噪声重采样。

**阶段 1：候选族上限盘点（1–2 天，先做）**
- 11 格 × 候选库：16–32 相位偏移、hold 变体、按桶 hold、catch+spin 分段、幅度/增益；在选择集（小样本筛选 → top 全量）算 oracle 并集。
- **Gate**：hand-4 并集 <70–75% 就先扩候选族，不进入选择器训练；若候选上限本身 <80%，给出“仅前两条放宽不够”的结论。

**阶段 2：闭环反馈控制（2–4 天）**
- PLL/相位锁定：读 θ、ω 连续小步修正 loop 相位/保持时间；
- 分段状态机：catch A → spin B；风险状态调 hold/幅度，不硬跳相位；
- 小参数黑盒搜索（CMA-ES/网格）在 A+B+C 上优化；带噪观测下比较单次/avg N/真实状态。
- **Gate**：D/E 上 hand-4 ≥50–60%、hand-5 ≥85–90%；否则先做失败模式诊断（早掉/晚掉/转速不足/未接住）。

**阶段 3：选择器 + 集成（1–2 天）**
- 用 A+B+C 的 per-drop 候选标签训练 `f(eye/早期轨迹)`（kNN/树/小线性），噪声增强；与阶段 2 闭环组合。
- 严格 D/E/F 留出；把 `phase_global`/多 loop/反馈控制器接入 `meta_loop.py`，产出脚本、报告、文档、测试。
- 达不到 80% 则如实报告每格差距与下一步选项（腕部/输入/改口径）。

---

## 5. 复现与仓库结构

### 5.1 环境

```bash
cd pen-spin
python3.12 -m venv .runtime/venv
.runtime/venv/bin/pip install -r runtime/requirements.txt   # numpy==2.2.6, mujoco==3.15.0
```

`.runtime/` 不入库（含 venv 与轨迹缓存，约 170 MB）；`runtime/scene.npz`（4.3 MB，Dex5-S 场景）随仓库分发。

### 5.2 快速验证

```bash
node test/run.mjs          # 数据/客户端/缓存辅助测试
node test/host.mjs         # Host 路由、轨迹缓存命中/重算、校验（需要 .runtime/venv）
```

### 5.3 评测 / 复现命令

```bash
# 官方 128 汇总（会重算并写 data/summary.json；慎用覆盖）
.runtime/venv/bin/python runtime/simulate.py summary --workers 8 --out data/summary.json

# 留出 D/E 评估（泛化版脚本）
.runtime/venv/bin/python runtime/eval_holdout.py --scripts-dir runtime/policies/generalized --cells base:hand-4 --start 845742 --count 256

# 脚本的脚本 2.0：official（T 上 target 80%，允许 fine_phase）
.runtime/venv/bin/python runtime/meta_loop.py --mode official --cells base:hand-4 --target 80 --out-dir runtime/policies/meta-official --report data/meta-loop-official.json

# 脚本的脚本 2.0：generalize（A+B+C 选择，D/E 留出，禁止 fine）
.runtime/venv/bin/python runtime/meta_loop.py --mode generalize --cells base:hand-5 --target 80 --out-dir runtime/policies/meta-generalized --report data/meta-loop-generalize.json

# 反馈/多 loop 原型实验脚本（本轮）
PYTHONPATH=runtime .runtime/venv/bin/python docs/experiments/probes/fb_moreobs.py
```

### 5.4 文件地图

| 路径 | 内容 |
|---|---|
| `runtime/generate_hand_policies.py` | 底层生成器：五层参数化（global/hold/phase/trim/fine）、`EvalPool`、`emit_script`、`verify_script`、`params_from_script`、`bucket_hold`、`_run_targets` |
| `runtime/meta_loop.py` | 脚本的脚本 2.0：official/generalize 模式、诊断、算子库（`hold_global`/`hold_bucket`/`phase_sub`/`fine_phase`）、报告/日志 |
| `runtime/generalize_hands.py` | 选择集扫 hold（v1 泛化） |
| `runtime/eval_holdout.py` | 任意起始/数量种子评测 |
| `runtime/feedback_lab.py` | 本轮新增：多 loop/分段 + 反馈观测（z/tilt/ω/touched）+ 状态日志/记录初始状态；baseline 与开环一致 |
| `runtime/simulate.py` | 单次落笔、轨迹、`summary`、`drop(seed)`；与 `unitree/eval.py` 同规则 |
| `runtime/robustness.py` | 随机手指长度鲁棒性 |
| `runtime/policies/365b-*.py` | 官方固定 128 脚本（fine 版） |
| `runtime/policies/generalized/` | 泛化 v1（无 fine，A+B+C 选 hold） |
| `runtime/policies/meta-official/`、`meta-generalized/` | meta_loop 产物 |
| `data/` | `summary.json`、`robustness.json`、`policies.json`、`generalized.json`、`meta-loop-*.json/jsonl`、`sweep/` |
| `docs/METHODOLOGY.md`、`docs/EXPERIMENTS.md` | 方法论 + 实验记录（§10 hand-3、§11–§14 泛化/meta、§15 Unitree 调研、§16 前两条放宽） |
| `docs/experiments/logs/`、`probes/` | 本轮及历史日志/脚本（`fb_pilot`、`fb_nudge`、`fb_select`、`fb_moreobs`、`phase_sel`、`oracle_union*` 等） |
| `index.js`、`client.js`、`locale/`、`icon.svg`、`cordis.patch.yml` | DSH 右侧栏「转笔」插件（3D 回放 + 128 格热力图 + 缓存/自动刷新）；插件部分见 `README.md` |
| `test/` | `node test/run.mjs`、`node test/host.mjs` |

---

## 6. 已知限制（阅读数据前请先看）

- 官方 128 的高分（92–100%）是固定 seed 的 specialist 结果，**不要当作新种子期望**；留出 D/E 平均 45.8%，单格最高 78.9%。
- oracle 并集是“per-seed 事后选候选”，不是可部署策略；样本只有 32–64 个 seed，存在抽样误差。
- 本轮反馈/选择器结果基于 32–96 个选择种子的原型；正式结论需要 256 种子全量复核 + 噪声重采样。
- hand-3 仍 0/128；`handScripts` 不含 hand-3，未在 11 格平均内。
- CPU MuJoCo 与论文 GPU Warp 评测有微小接触差异；换 MuJoCo 版本/CPU 可能翻转边缘 seed（已实测 4 位小数舍入可翻转 hand-1/845301）。
- 实验日志/探针保留了探索期的失败尝试（负结果与正确结果一样重要），不要只引用其中单个数字。
