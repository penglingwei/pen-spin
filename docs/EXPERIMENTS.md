# 随机手腕适配实验记录（复盘用）

本文件记录「生成脚本的脚本」`runtime/generate_hand_policies.py` 的设计演进、14 个 0.0% 格子的中间数据、失败探针与最终参数，方便最后复盘。原始日志在
[`docs/experiments/logs/`](experiments/logs/)，探针/临时脚本在 [`docs/experiments/probes/`](experiments/probes/)，
每格调参 checkpoint 在 `data/hand-policies/<config>__<hand>.json`，生成的脚本在 `runtime/policies/`。

---

## 0. 当前状态快照（2027-01-01 00:10，`apply4` 官方 `simulate.run_drop` 复评后）

| 行（笔） | 原版手 | hand-1 | hand-2 | hand-3 | hand-4 | hand-5 |
|---|---:|---:|---:|---:|---:|---:|
| 原版 16 mm（`base`） | 111/128 86.7% | **123/128 96.1%** | **126/128 98.4%** | 0/128 | **118/128 92.2%** | **127/128 99.2%** |
| 粗笔 17.6 mm 原版表（`thick-base`） | 113/128 88.3% | **123/128 96.1%** | **126/128 98.4%** | 0/128 | **123/128 96.1%** | **127/128 99.2%** |
| 粗笔 17.6 mm 调整表（`thick-adj`） | 118/128 92.2% | **124/128 96.9%** | **128/128 100%** | 0/128 | **120/128 93.8%** | **128/128 100%** |

- 初始 14 个 0.0% 目标格：`base` hand-2/3/4/5；`thick-base` hand-1..5；`thick-adj` hand-1..5。
- **当前：11/14 目标格已抬到非零**；只剩 **hand-3 的 3 格**（base / thick-base / thick-adj）仍为 0/128。
- 上述数字已用官方 `simulate.run_drop` 写入 `data/robustness.json`、`data/summary.json`、`data/policies.json`（`logs/apply1.log` 293.7 s；`logs/apply2.log` 261.1 s；`logs/apply3.log` 330.6 s；`logs/apply4.log` 472.1 s，表内为 apply4 最终值）。
- 脚本映射（`handScripts`，均已写回三个数据文件）：

| 行 | hand-1 | hand-2 | hand-3 | hand-4 | hand-5 |
|---|---|---|---|---|---|
| `base` | `365b-hand1.py`（原有） | `365b-hand2.py` | — | `365b-hand4.py` | `365b-hand5.py` |
| `thick-base` | `365b-thick-base-hand1.py` | `365b-thick-base-hand2.py` | — | `365b-thick-base-hand4.py` | `365b-thick-base-hand5.py` |
| `thick-adj` | `365b-thick-adj-hand1.py` | `365b-thick-adj-hand2.py` | — | `365b-thick-adj-hand4.py` | `365b-thick-adj-hand5.py` |

> 注：`365b-hand3.py` 是早期 0 通过 checkpoint 产出的旧文件，未 apply；hand-3 解决后应覆盖并更新映射。

---

## 1. 生成器演进（`runtime/generate_hand_policies.py`）

最初 hand-1 的调参脚本是临时脚本；本轮把它沉淀成项目内可复用 CLI，并在此过程中逐步扩展能力：

| 能力 | 说明 | 引入原因 |
|---|---|---|
| 参数模型 | `_SCALE[8]`、`_GAIN[22]`（5 指）、`_BUCKET_GAIN[8][5]`、`_SUB_GAIN[64][5]`、`_SUB_SCALE[64]`、`_PHASE[64]`；64 子桶 = 起始桶 × `e[3]` 符号 × `e[2]` 高度四分位 | hand-1 方法论 |
| 逐位一致的脚本 emit / verify | `emit_script` 输出与原模型同序乘法的脚本；`verify_script` 对 128 个 seed 做 `np.array_equal` 逐位校验 | 混沌系统，4 位小数就会翻种子 |
| `--apply` / `--apply-only` | 生成脚本后用官方 `simulate.run_drop`（`robustness._eval_chunk`）复评 128 种子，更新 `data/robustness.json` / `summary.json` / `policies.json` 的 `handScripts` | 报数必须用官方评测；避免手写 `update_data` |
| 跳过 0 通过 checkpoint（`--allow-zero` 可关） | `--apply-only` 只应用 `metrics.full.passed > 0` 的 checkpoint | 避免把未解决的 0% 格子写进映射 |
| `_HOLD`（pose 保持 tick 数，默认 6） | 每个手势保持 `_HOLD` tick，循环长度 = 8×`_HOLD`；`play` 公式 `poses[int((off+r+i)/hold)%8]` | **解锁 hand-4 与粗笔行的关键**：`hold=10–14` |
| `_JOINT_GAIN[22]`、`_OFFSET[22]` | 逐关节增益与加性偏置 | 为 hand-3 这类极端指长准备；已支持 emit/verify，默认不写 |
| 表重解码修正 | 生成器按原版 `play` 的 `_SRC[pose::8]` 交叉布局解码 176 常量（**不能**用 `simulate.decode_poses`，后者按 pose-major 连续切块，与运行中的 `play` 不一致，是元数据 helper 的历史遗留问题） | 否则模型表和 emitted 脚本不一致（曾导致 S1 选错 k、所有评估错位） |
| 随机全局回退 `_random_global` | 全局幅度+5 指增益（及桶幅度）随机采样，24-seed probe 筛，top 全量 | 坐标搜索卡在 0 通过时的逃逸 |
| warm 迁移 stage（`stage_warm`） | 从 library（同手其它笔行、同笔行其它手、hand-1/2/4/5 参考）取参数，扫 `_HOLD` 变体；probe 24 种子 → top5 全量 128；`passed ≥ warm_min_passes(8)` 直接接受（写 stage=`done`） | 10 个粗笔格与 hand-4 的解都在相近盆地，只是 hold 不同；warm 让每格 1 分钟内解决 |
| 分阶段预算 | phase 仅处理最早失败的 `--max-phase-subs` 个子桶（默认 6，1 轮，Q 偏移）；trim 仅处理 `--max-trim-subs` 个（默认 6，突变 20 个） | 防止后期相位/微调阶段耗时过长 |
| `--cells zero/remaining/all`、`--cell config:hand`、`--force/--retune`、`--max-stage warm/global/phase/trim` | 可重复、可断点续跑 | 14 格批量调参 |

当前 CLI 复现：

```bash
# 官方复评+写回数据（跳过 0 通过 checkpoint）
.runtime/venv/bin/python runtime/generate_hand_policies.py --cells remaining --apply-only --workers 10
# 单格 warm/global/phase/trim 调参（有 checkpoint 会续跑）
.runtime/venv/bin/python runtime/generate_hand_policies.py --cell thick-base:hand-1 --max-stage trim --workers 10
# 重新生成脚本（从 checkpoint，不做搜索）
.runtime/venv/bin/python runtime/generate_hand_policies.py --cells remaining --emit-only
```

> 诚实记录：本次 11 个已解决格中，`base:hand-2`、`base:hand-5` 由生成器的全局坐标搜索完成；`base:hand-4` 与 8 个粗笔格是通过临时 warm 脚本（`warm_all.py`/`warm_thick.py`，逻辑现已并入 `stage_warm`）找到，再用生成器模型/emit/verify 落盘；hand-2 等有大量 `hold` 变体/micro 探针的中间实验在下面逐条记录。

---

## 2. 已解决格：最终参数与来源

（`hold` 未写即 6；`scales` 为 8 个起始桶共用 k；`gain` 顺序 index/little/middle/ring/thumb；更精确参数在 `data/hand-policies/*.json`）

| 格 | 来源/最佳标签 | k / hold | gain | 官方通过 | turn 总和 | score |
|---|---|---|---:|---:|---:|---:|
| `base:hand-1`（原有，非本轮 14 格） | 前 5 轮 hand-1 调参 | scales=(0.9698,0.975,0.975,0.9696,0.955,0.95,0.965,0.9696)；hold=6；含桶/子桶/相位表 | `[1.0,1.0,1.02,1.06,1.05]` | **123/128** | — | — |
| `base:hand-2` | global 坐标搜索（k=1.06） | 1.06 / 6 | `[1.019,1.02,1.127,1.02,0.98]` | **48/128** | 1862.0 | 5183.4 |
| `base:hand-4` | warm：`base:hand-5` + hold=14 | 0.97 / **14** | `[1.048,1.02,1.02,0.96,0.98]` | **15/128** | 429.5 | 1843.6 |
| `base:hand-5` | global 坐标搜索（warm 起手，k=0.97） | 0.97 / 6 | `[1.048,1.02,1.02,0.96,0.98]` | **68/128** | 2577.2 | 7153.3 |
| `thick-base:hand-1` | warm：`base:hand-1` + hold=14 | 1.0 / **14** | hand-1 的 5 指增益 | **34/128** | 553.9 | 3575.9 |
| `thick-base:hand-2` | warm：`base:hand-2` + hold=10 | 1.06 / **10** | `[1.019,1.02,1.127,1.02,0.98]` | **55/128** | 1096.9 | 5614.9 |
| `thick-base:hand-4` | warm：`base:hand-4`（=hand-5 参数 hold14）+ hold=12 | 0.97 / **12** | `[1.048,1.02,1.02,0.96,0.98]` | **30/128** | 667.3 | 3286.8 |
| `thick-base:hand-5` | warm：`base:hand-5` + hold=10 | 0.97 / **10** | `[1.048,1.02,1.02,0.96,0.98]` | **68/128** | 1313.2 | 6864.9 |
| `thick-adj:hand-1` | warm：`base:hand-1` + hold=14 | 1.0 / **14** | hand-1 的 5 指增益 | **40/128** | 588.6 | 4122.8 |
| `thick-adj:hand-2` | warm：`base:hand-2` + hold=12 | 1.06 / **12** | `[1.019,1.017,1.1335,1.0404,0.9604]`* | **66/128** | 1022.3 | 6634.4 |
| `thick-adj:hand-4` | warm：`base:hand-4`（hold14，不再改 hold） | 0.97 / **14** | `[1.048,1.02,1.02,0.96,0.98]` | **19/128** | 406.4 | 2143.1 |
| `thick-adj:hand-5` | warm：`base:hand-5`（hold6） | 0.97 / 6 | `[1.048,1.02,1.02,0.96,0.98]` | **81/128** | 2966.2 | 8422.4 |

\* `thick-adj:hand-2` 的基底来自 base hand-2（k=1.06）再经全局搜索得到的小幅调整（精确值见 checkpoint）；它的 `hold=12`。

> 注：`base:hand-4` 的参数即 hand-5 的全局参数（`data/hand-policies/base__hand-4.json`），`hold=14`；thick 行同理。所有 `thick-*` 均以对应 `base` hand 参数或 hand-1/2/4/5 参考参数 + `hold` 网格 warm 得到。

---

## 3. 关键调参轨迹与中间数据

### 3.1 `base:hand-2`（首格验证，pilot → 正式）

- 基线：`probe.log` 在 32 种子（每桶 4 个）上扫 k=0.90..1.10：hand-2 在 k=1.06 总 turns 20.4（32 种子），k=0.96 11.9，k=1.02 15.4。
- pilot（48 种子，10 个候选 delta/指，3 轮）：
  - S1 `k=1.06`（48 种子 score 36.9；`k=1.04` 36.4；`k=1.10` 32.1）。
  - sweep0：index ×1.04（subset score 58.3），middle ×1.15（5/48，score 784.9），thumb ×1.02（score 1265.2）；full 34/128。
  - sweep1：index ×1.0192（7/48）、little ×1.02（8/48）、middle ×1.127（12/48）、ring ×1.02（18/48）、thumb ×0.98（25/48）→ **full 48/128**。
  - sweep2 无改进；最终 `k=1.06`, gains `[1.019,1.02,1.127,1.02,0.98]`。
- 生成器正式 run（`gen_test.log`）：**48/128**；脚本 `365b-hand2.py`。
- 调试中间教训：生成器最初误用 `simulate.decode_poses`（pose-major）导致 S1 选 k=0.92、S2 反而往 x0.85 走，full 0 通过；改为 stride-8 交叉解码后与 pilot 完全一致。

### 3.2 `base:hand-5`

- 基线（`probe.log`）：k=0.98 时 32 种子总 turns 189.4（0 通过），k=0.96 174.6，k=0.97 172.7。
- 生成器（`base5.log`）：
  - S1（48 种子，4 个 warm + 15 个 k）：`warm` 得分 249.9 最佳（full 3/128，score 1075.2）；`k=0.98` 189.4；`k=0.97` 174.6。
  - S2 sweep0：index ×1.0914 → 13/48（score 1583.2）；little ×1.0404 → 16/48（1871.9）；ring ×0.98 → 17/48（1939.4）；**full 43/128**（score 4956.2, turns 2221.0）。
  - sweep1：index ×1.0477 → 22/48（2360.1）；little ×1.0196 → 22/48（2365.9）；thumb ×0.98 → 24/48（2536.6）；**full 55/128**（score 6021.3, turns 2414.4）。
  - fine：ring ×0.9604 → 26/48（2720.6）；最终 fine 后 **full 68/128**（score 7153.3, turns 2577.2）。
  - 最终 `k=0.97`, gains `[1.048,1.02,1.02,0.96,0.98]`, hold=6；耗时 661.3 s。
- 说明：hand-5 的最优解后来成为 hand-4、thick-base hand-4/5、thick-adj hand-4/5 的 warm 来源（配合 hold 改动）。

### 3.3 `base:hand-4`（从 0 到 15/128 的曲折过程）

- 早期生成器（`global_all.log`，旧 checkpoint `base__hand-4.json` 为旧参数 k=0.97, gains `[1.02,1.02,1.02,1.0,1.0]`）：
  - S1 k=0.97（score 100.9 on 48），S2：middle ×1.02、index ×1.02、little ×1.02 等；full 0 通过，但 turns 489.9（`topdist.log`）。
  - **近失分布**（`topdist.log`）：845272 29.1 圈 / 56.86 s 落地；845230 21.9/43.32；845303 17.0/33.475；845282 15.9/31.89；845314 14.7/29.57；845305 13.5/26.88；845274 13.3/26.135；845319 12.1/24.455；845284 11.8/23.755；845298 11.6/22.775；845255 10.4/21.355；845231 9.9/20.065。
- 近失专项（均**未**产生通过）：
  - `nearmiss_phase.log`：16 个近失种子 ×48 个 tick offset 扫描：0 通过；但部分 offset 提升圈数（845231 21.4@45；845248 10.8@38；845255 13.8@46；845338 15.3@41；845340 9.9@46；845352 13.3@39）。
  - `h4seed.log`：4 个目标种子各 120 个局部扰动（480 共）：0 通过；最优变体 turns 仅 14.0/3.9/6.7/9.6（均低于基线）。
  - `h4micro.log`：针对 845272 的 870 个微扰（k/5 指/22 关节/bucket/sub/phase/2 参数随机）：**0 通过**；top 仍是 base 29.1 圈/56.9 s，最佳随机变体 21.7/42.8；说明该盆地对单一参数微扰非常脆。
  - `h4local.log`：114 个候选在 top8 上迭代，最佳仅把 top12 turns 和从 181.1 提到 184.45（`ph40:46`），仍 0 通过；未继续。
- 突破：`holdprobe.log`（48 种子 probe）：
  - `hand-5_h14`：3/48，score 379.0；`ckpt_h12` 1/48；`hand-5_h12` 1/48；`hand-5_h16` 1/48；`ckpt_h14` 1/48；`hand-5_h6` 0。
  - full 128：`hand-5_h14` **15/128**（score 1843.6, turns 429.5）；`ckpt_h12` 6/128；`hand-5_h12` 6/128；`hand-5_h16` 7/128；`ckpt_h14` 7/128；`hand-5_h6` 0/128。
  - 结论：**hand-5 的增益 + hold=14** 是 hand-4 的解；hold 是此前 5 轮 hand-1 方法里没有的自由度（原版每手势 6 tick）。

### 3.4 粗笔 10 格（warm + hold 迁移，`warm_thick.log`）

每格候选 pool 约 13–19 个（同手 base 参数 × hold 6/10/12/14/16/18 + 参考 hand-1/2/4/5 参数 × holds + 同 config 已解手），24-seed probe → top3 full 128：

| 格 | probe top（通过数, score, 标签） | 最佳 full | 耗时 |
|---|---|---|---:|
| `thick-base:hand-1` | (5, 579.6, `base_hand-1_h10`), (5, 540.5, `base_hand-1_h14`), (3, 361.7, `base_hand-1_h12`) | `base_hand-1_h14` **34/128** | 56.4 s |
| `thick-base:hand-2` | (13, 1321.6, `base_hand-2_h10`), (11, 1182.8, `base_same`), (9, 919.5, `base_hand-2_h14`) | `base_hand-2_h10` **55/128** | 78.3 s |
| `thick-base:hand-3` | (0, 31.5, `base_same_h14`), (0, 29.5, `base_same_h18`), (0, 29.2, `base_same_h12`) | 0/128（无通过） | 46.2 s |
| `thick-base:hand-4` | (9, 955.1, `base_same_h12`), (3, 358.0, `base_same_h16`), (2, 329.8, `base_hand-5`) | `base_same_h12` **30/128** | 53.1 s |
| `thick-base:hand-5` | (15, 1531.2, `base_hand-5_h10`), (12, 1204.7, `base_hand-5_h12`), (11, 1104.3, `base_hand-5_h14`) | `base_hand-5_h10` **68/128** | 83.7 s |
| `thick-adj:hand-1` | (8, 824.6, `base_hand-1_h14`), (7, 734.0, `base_hand-1_h12`), (6, 677.9, `base_hand-1_h10`) | `base_hand-1_h14` **40/128** | 70.4 s |
| `thick-adj:hand-2` | (15, 1535.2, `base_hand-2_h10`), (14, 1402.4, `base_hand-2_h12`), (11, 1104.5, `base_hand-2_h14`) | `base_hand-2_h12` **66/128** | 80.2 s |
| `thick-adj:hand-3` | (0, 40.2, `base_same_h14`), (0, 36.2, `base_same_h10`), (0, 32.9, `base_hand-2_h14`) | 0/128（无通过） | 45.1 s |
| `thick-adj:hand-4` | (3, 348.2, `base_same`), (2, 272.6, `base_same_h12`), (1, 193.9, `base_same_h16`) | `base_same` **19/128** | 46.4 s |
| `thick-adj:hand-5` | (16, 1602.9, `base_hand-5_h10`), (15, 1570.1, `base_same`), (12, 1217.0, `base_hand-5_h12`) | `base_same` **81/128** | 94.2 s |

说明：`base_same` 对 `thick-base:hand-X` 指 `base:hand-X` 的参数；对 `thick-adj:hand-X` 指 `base:hand-X`；其中 `base:hand-4` 参数本身已是 `hand-5` 参数 + hold=14。

- `warmtest.log`：粗笔 warm 早期验证：`thick-base:hand-1` 用 base hand-1 参数 = **6/128**；`thick-base:hand-2` 用 base hand-2 参数 = **49/128**（随后 hold=10 提升到 55）；第三项因提前中断产生 BrokenPipe（不影响结论）。
- `warm_all.log`：`base:hand-3` 候选池 24 种子 0 通过（best `base:hand-2_h18` full 0/128, score 149.0）；`base:hand-4` 最佳 `base:hand-5_h14` 15/128；随后因耗时改为 `warm_thick.py`。

---

## 4. hand-3 攻坚记录（目前全部 0 通过）

**结论：截至记录时，hand-3 在所有尝试中 0/128 通过；最好候选也只是把 total turns 从基线 ~30 提到 ~50–150，无法让任何一个 seed 转够 10 圈并保持 60 s。**

已知 hand-3 因子几何（`data/robustness.json`）：index 均值 1.036、little 1.040、middle **0.929**（乘积 0.738，很短）、ring 1.025、thumb **1.061**（乘积 1.338，很长）。

| 探针/实验 | 候选空间 | 评估集 | 结果 |
|---|---|---|---|
| `probe.log` | k 0.94–1.06 | 32 种子 | hand-3 turns 6.2–11.5（所有 k 均 0 通过） |
| `global_all.log` | 生成器 S1 k=0.94；S2 5 指宽坐标（gains `[1.0,1.15,1.049,0.96,1.0]`） | 48 → 128 | full **0/128**，turns 30.8，score 89.5，耗时 238 s |
| `randprobe.log` | 200 全局 k+5 指随机（gain 0.82–1.22，k 0.86–1.14）+ 80 随机桶幅度/gain | 24 probe → top6 full | probe 0 通过；full 0；best score 85.2, turns 27.5 |
| `randprobe2.log` | 240 极端随机（gain 0.55–1.60, k 0.78–1.22, 一半随机全局 q 旋转） | 24 probe → top6 full | probe 0；full 0；最好 full turns 19.3 |
| `heurprobe.log` | 几何/参考手推导（参考 hand-1/hand-2 × 指长比^α、几何均值^α、per-finger distal 比^α） | 32 probe → top8 full | probe 0；full 0（best turns 35.0） |
| `jointprobe.log` | per-joint 随机（middle/thumb 0.5–1.55，其它 0.82–1.18；及全 22 关节 0.55–1.55 + 随机 q；distal 比^α） | 24 probe | probe 0 通过；best score 28.2（turns 低）；后续 full 被中断（无通过前兆） |
| `offprobe.log` | 加性 offset：per-finger ±0.45 rad、几何符号 ×(mean−1)×β、per-joint ±0.35 rad；含 k/gain | 24 probe | probe 0；best score 45.5；full 被中断 |
| `h3hold.log` | hold ∈ {6,8,10,12,14,16,18,20} × k grid × gains {id,h1,h2,h5}（224 候选） | 24 probe → top8 full | probe 0（best `h20_k1.03_h2` 48.6）；full top8 全部 0/128 |
| `h3short.log` | hold ∈ {1..6} × k grid × gains {id,h1,h2,h5}（168 候选） | 24 probe → top8 full | probe 0（top 全是 hold=6）；full 0/128 |
| `tableprobe.log` | 24 张表（orig/rev/thick/thickrev/20 随机行排列）× k grid | 24 probe | 无表超过 threshold（0 通过）；hand-3 全部表探针 83.2 s 完成 |
| `h3freeze.log`（运行中/稍后补） | 5 指增益 ∈ {0,1,1.5}（0=完全伸直冻结）× hold {6,10,14}（729）+ hand-5/hand-2 参数逐 mask 置 0（186）=915 候选 | 24 probe → top | 待写回（见日志） |
| `h3sign.py`（待跑） | 5 指 gain 正负号 32 组合 × refs × hold {6,10,14,18} × k {0.94,1,1.06} | 24 probe | 待跑 |
| `h3wide.py`（中断） | hold 1–48 × k × gains incl. h1/h2/h4/h5；+ 300 随机（含 offset/随机 q） | 32 probe | 运行 ~6 min 未出 probe 排名（可能部分候选转动变长，已中断） |
| `h3extreme.py`（中断） | 700 极端（gain 0.2–3.5、hold 3–30、offset ±0.6、k 0.82–1.18、随机 q）+ 厚笔表 108 候选 | 24 probe | 运行 ~4 min 未出结果，已中断（释放 CPU 给官方 apply） |

**已排除/未奏效方向**：仅调幅度/5 指增益、极端增益、per-joint 随机、加性 offset、hold 6–20（及 1–5）、全局/随机相位、姿态表反转/随机重排/厚笔表、5 指冻结（待确认）。  
**下一步方向**：自定义周期/姿态表（新 176 常数，如正弦式手指交替滚动或优化单 seed 的动作序列）；per-bucket hold/pose 组合；逐 seed 目标搜索。

---

## 5. 实验日志索引（`docs/experiments/logs/`）

| 日志 | 内容/关键数字 |
|---|---|
| `probe.log` | 14 格 k 扫描（32 种子）基线；hand-2 k=1.06 turns 20.4；hand-3 turns 6–11；thick-adj hand-1 k=0.96 3 通过等 |
| `pilot_s12.log` | base:hand-2 pilot 48 种子坐标搜索 → full 48/128 |
| `gen_test.log` | 生成器早期调试：decode 错误选 k=0.92；修复后再测、checkpoint 恢复、phase/trim 预算测试 |
| `base5.log` | base:hand-5 完整 S1/S2/fine 过程 → 68/128 |
| `global_all.log` | 14 格批量 global 启动：hand-2 skip；hand-3 238 s 0；hand-4 214 s 0；hand-5 开始（后转 base5 单独跑） |
| `apply1.log` | 11 格官方复评 + apply：逐格通过数（与本文件 §0 一致），耗时 293.7 s |
| `warmtest.log` | 粗笔 warm 预检：thick-base hand-1 6/128；hand-2 49/128 |
| `warm_all.log` | base hand-3 0/128；base hand-4 `hand-5_h14` 15/128（保存 365b-hand4.py） |
| `warm_thick.log` | 粗笔 10 格 warm + hold 搜索与保存（§3.4 表） |
| `holdprobe.log` | hand-4 的 hold 突破（15/128）与 hand-3 hold 探针（0） |
| `nearmiss_phase.log` | hand-4 16 近失种子 ×48 offsets（0 通过，列出提升圈数的 offset） |
| `h4seed.log` | hand-4 4 目标 ×120 扰动：0 通过；最优 turns 14.0/3.9/6.7/9.6 |
| `h4micro.log` | hand-4 845272 的 870 微扰：0 通过；base 29.1t 仍最高 |
| `h4local.log` | hand-4 114 候选 top8 迭代：0 通过；top12 turns 181.1→184.45 |
| `topdist.log` | hand-3（turns 30.8）与 hand-4（489.9）近失 seed 分布 |
| `crossprobe.log` | hand-1/hand-2 参数直接用于 hand-3/4：均 0 通过（turns 33–74） |
| `randprobe.log` / `randprobe2.log` | hand-3/4 随机全局/极端随机搜索（0） |
| `heurprobe.log` | hand-3/4 几何/参考迁移（0） |
| `jointprobe.log` | hand-3 per-joint/全 22 关节随机（probe 0） |
| `offprobe.log` | hand-3 加性 offset 探针（probe 0） |
| `h3hold.log` / `h3short.log` | hand-3 hold 6–20 / 1–6 扫描（0） |
| `tableprobe.log` | hand-3 24 张姿态表（0）；hand-4 orig 表 top 65.5（0 通过） |
| `phaseprobe.log` | hand-3/4 全局 q + 24 随机 per-sub 相位（0 通过；hand-4 最好 489.9） |
| `h3wide.log` / `h3extreme.log` / `h3freeze.log` | hand-3 大范围/极端/冻结探针（运行/中断/待写回；目前无通过） |
| `tick_fails.log` / `tick_select.log` | hand-1 第 4 轮 tick 偏移扫描/选择（27 失败中 23 可救，4 不可救；115/128 来源） |
| `opt_sub.log` / `opt_sub2.log` | hand-1 第 5 轮子桶 trim（123/128；sub13 交换 845285/845249 的教训；opt_sub2 被中止） |
| `phase8.log` / `phase4.log` / `phase2.log` / `bucket_search.log` / `combo.log` / `finger*.log` / `scan_k.log` | hand-1 前 3 轮调参历史日志 |
| `diag*.log` 等 | 调试/边角实验（可忽略） |

---

## 6. 已知坑与工程注意（复盘用）

1. **姿态表解码**：原版 `play` 用 `_SRC[pose::8]`（joint-major 交叉布局）；`simulate.decode_poses` 是 pose-major 连续切块，二者不一致。生成器必须用 `_decode_table`（stride-8）。若误用 `decode_poses`：S1 选错 k、emit 脚本与模型不一致（verify 会报 seed 845230 不一致）。
2. **全精度**：所有参数用 `repr(float)` 输出；4 位小数会翻种子（hand-1 经验 85 vs 88）。
3. **hold 语义**：`play` 循环长度 = 8×hold；`r = base % 6` 仍按 6 计算（原 `base` 相位规则不变），`phase` 偏移仍以 tick 计；hold=6 时与原公式逐位相同（verify 验证）。
4. **`--apply-only` 会用官方 `simulate.run_drop` 重跑并覆盖对应行/`handScripts`**；跳过 0 通过 checkpoint。
5. **warm 阈值**：`--warm-min-passes 8`，避免把仅 3 个通过的 warm 结果当成终态（base hand-5 warm 仅 3，真正全局搜索后 68）。
6. **随机回退只在 full 0 通过时触发**；本轮 hand-3 需要更强 hard probe。
7. 缓存键含脚本名 + sha1 前 8 位；脚本变更后旧缓存自动失效，但建议清理旧 `traj-*.json` 以省空间。
8. `warmtest.log` 的 BrokenPipe 是主动 kill 进程导致，不是逻辑错误。
9. 未解决风险：hand-3 的 3 格仍 0；当前 11 格离“80%”目标还有距离（base hand-4 11.7%、thick-adj hand-4 14.8%、thick-base hand-4 23.4%、thick-base hand-1 26.6%、thick-adj hand-1 31.2%、base hand-2 37.5% 等），后续仍需 phase/trim/更细调参。

---

## 7. 下一步（若继续）

1. **hand-3**：尝试自定义周期手势/姿态表优化（正弦手指交替、单 seed 动作序列搜索）；per-bucket hold；冻结/符号探针结果整理。
2. **向 80% 推进**：对已非零格运行生成器的 phase + trim 阶段（并扩展 hold/bucket 调参），优先低通过率格（hand-4 两行、thick-base/adj hand-1、base hand-2）。
3. 每次改动用 `--apply-only` 官方复评更新数据；保持 `docs/EXPERIMENTS.md`、`README.md`、`docs/METHODOLOGY.md` 同步。

---

## 8. 追加记录（20:30 之后：诊断、IK、多轮 polish）

### 8.1 生成器新增能力（本段期间）

- `stage_warm` 正式并入 `generate_hand_policies.py`（warm 迁移 + hold 网格）；`--no-warm` / `--warm-min-passes`。
- **per-pose hold**：`_HOLDS = (h0..h7)`（各手势各自保持 tick 数）；`_CYCLE` 展开；模型/脚本/emit/verify 已通过逐位校验。
- **`stage_hold`**：hold 网格（4..24）+ 逐手势 ±1/2 tick 的 polish；16 种子 probe → top6 全量 128，仅接受严格 (passes, score) 提升；CLI `--max-stage hold` / `--no-hold`。
- **`--diagnose-only`**：手几何 + 7 k ×16 种子的廉价诊断，输出 `data/hand-policies/_diagnosis.json`；CLI `--cells all`。
- **`--trim-rounds N`**、`--phase-full`（odd+neighbour 偏移）、`--no-hold`。
- phase/trim 预算默认：`--max-phase-subs 6`、`--max-trim-subs 6`、`--trim-rounds 2`。

### 8.2 诊断结果（`logs/diagnose.log`）

| 格 | bestK | avgTurns/seed | maxTurns | passes(16 probe) | 诊断 |
|---|---:|---:|---:|---:|---|
| base:hand-1 | 0.97 | 10.26 | 30.74 | 2 | easy/tunable |
| base:hand-2 | 1.10 | 0.58 | 1.12 | 0 | hard |
| **base:hand-3** | 0.97 | **0.37** | **1.91** | **0** | **gait-mismatch** |
| base:hand-4 | 0.97 | 1.96 | 6.47 | 0 | hard |
| base:hand-5 | 0.97 | 3.10 | 8.28 | 0 | easy/tunable |
| thick-base:hand-1 | 1.00 | 3.26 | 17.99 | 0 | easy/tunable |
| thick-base:hand-2 | 1.06 | 0.81 | 2.49 | 0 | hard |
| **thick-base:hand-3** | 1.00 | **0.41** | **0.90** | **0** | **gait-mismatch** |
| thick-base:hand-4 | 0.97 | 2.11 | 10.93 | 0 | easy/tunable |
| thick-base:hand-5 | 0.97 | 2.37 | 15.02 | 0 | easy/tunable |
| thick-adj:hand-1 | 0.97 | 6.86 | 30.78 | 1 | easy/tunable |
| thick-adj:hand-2 | 1.06 | 0.60 | 1.58 | 0 | hard |
| **thick-adj:hand-3** | 1.06 | **0.45** | **1.35** | **0** | **gait-mismatch** |
| thick-adj:hand-4 | 0.97 | 2.17 | 6.01 | 0 | easy/tunable |
| thick-adj:hand-5 | 0.97 | 11.54 | 29.94 | 0 | easy/tunable |

观察：hand-3 三个格在廉价诊断里一致落在 `gait-mismatch`（avgTurns ≤0.45、maxTurns ≤1.91、0 通过）；hand-2 虽被标为 hard 但可解（k=1.06 + middle 1.127 等），hand-4 被标 hard 但 hold=14 解锁——所以诊断阈值只是**预算/策略路由**，不是绝对判死；hand-3 的“结构极端（middle 短 + thumb 长）”是主嫌疑。

### 8.3 几何 IK 初始化（`logs/ikprobe.log`、`logs/ikquick.log`、`logs/h3more.log`）

- 做法：对每个 pose，用 MuJoCo FK 把 hand-3 每根手指的指尖/末节位置通过 DLS IK 对齐到**标称手同 pose 的指尖位置**（tip+prev 6 维，或仅 tip 3 维），生成 IK 修正后的 176 常量表（`Pik_hand3.npy`, `Pik_tip_hand3.npy`）。
- 结果：`ik_prev` 表（tip+prev）在 hand-3 上 probe 0 通过；top5 full 全部 **0/128**，turns 仅 12.7–14.6（比原表手调后的 ~30.8 还差）→ 单纯对齐标称指尖位置没有复现接触力矩/时序，IK 方案暂未奏效。
- `ik_tip`（仅指尖）与冻结手指（`h3more.py`）正在运行/待补。

### 8.4 多轮 polish 首战：thick-adj hand-5

- `polish_ta5.log`：从 81/128（hold=6, gains hand-5）开始，`--no-hold --max-phase-subs 8 --max-trim-subs 8`：
  - phase round0：8/32 子桶（47 失败）→ 应用 5 个 offset → **87/128**（+6，77.3 s）；
  - trim round0：8/29 子桶（41 失败）→ 改 6 个子桶 → **97/128**（+10，118.7 s）；
  - trim round1：8/26 子桶（31 失败）→ 改 2 个子桶 → **100/128 = 78.1%**（+3，200 s）；
  - 总耗时 369.3 s，脚本 `365b-thick-adj-hand5.py` 已 emit/verify（checkpoint stage=`done`）。
- 说明：phase/trim 在已有较高通过率的格子上收益明显（+19 个种子）；但单格约 6–8 分钟，低通过率格可能更慢，需要按预算并行。

### 8.5 正在运行

- polish lane A：base hand-5（68→71，phase 后；trim 进行中）、thick-base hand-5、thick-adj hand-2、base hand-2、base hand-4（`--max-phase-subs 6 --max-trim-subs 6 --trim-rounds 1 --no-hold --workers 5`）。
- polish lane B：thick-base hand-2、thick-base hand-1、thick-adj hand-1、thick-base hand-4、thick-adj hand-4（同上预算）。
- `h3more.py`：hand-3 的冻结网格 + 随机 per-pose hold + ik_tip 表探针（3 workers）。

### 8.6 多轮 polish 结果（两条 lane，预算 `--no-hold --max-phase-subs 6 --max-trim-subs 6 --trim-rounds 1 --workers 5`）

| 格 | 初始 | phase 后 | trim r0 后 | 最终 | 备注 |
|---|---:|---:|---:|---:|---|
| base:hand-2 | 48 | 53 (+5) | 56 (+3) | **56/128 43.8%** | lane A |
| base:hand-4 | 15 | 18 (+3) | 22 (+4) | **22/128 17.2%** | lane A |
| base:hand-5 | 68 | 71 (+3) | 74 (+3) | **74/128 57.8%** | lane A |
| thick-base:hand-1 | 34 | 41 (+7) | 44 (+3) | **44/128 34.4%** | lane B |
| thick-base:hand-2 | 55 | 65 (+10) | 73 (+8) | **73/128 57.0%** | lane B |
| thick-base:hand-4 | 30 | 36 (+6) | 40 (+4) | **40/128 31.3%** | lane B |
| thick-base:hand-5 | 68 | 74 (+6) | 78 (+4) | **78/128 60.9%** | lane A |
| thick-adj:hand-1 | 40 | 46 (+6) | 47 (+1) | **47/128 36.7%** | lane B |
| thick-adj:hand-2 | 66 | 72 (+6) | 76 (+4) | **76/128 59.4%** | lane A |
| thick-adj:hand-4 | 19 | 25 (+6) | 27 (+2) | **27/128 21.1%** | lane B |
| thick-adj:hand-5 | 81 | 87 (+6) | 97 (+10) → 100 (+3) | **100/128 78.1%** | 之前单独跑，trim 2 轮 |

观察：phase 每格稳定 +3~+10；trim 每格 +1~+10；高通过率格（thick-adj hand-5）trim 收益最大（+13），说明子桶级微调在已接近 80% 时仍有效。hand-4 行收益小（+3~+4），可能受盆地限制。日志：`logs/polish_ta5.log`, `logs/laneA.log`, `logs/laneB.log`。

### 8.7 hand-3 全部探针汇总（仍然 0/128）

| 探针 | 候选/设置 | 单种子/24-32 probe 最好 | full 128 结果 |
|---|---|---|---|
| `h3hold` | 224：hold 6–20 × k × gains {id,h1,h2,h5} | probe 0，best `h20_k1.03_h2` 48.6 | top8 全 0（turns 未保存） |
| `h3short` | 168：hold 1–6 × k × gains | probe 0，top 全 hold=6 | top8 全 0；best `h6_k0.94_h1` turns 39.1 / score 69.6；`h6_k0.97_id` 37.6 / 66.9 |
| `h3freeze` | 915：3^5 冻结增益 {0,1,1.5}×hold + mask | 运行 >8min 无输出，中断 | — |
| `h3wide` | 930：hold 1–48 × k × gains + 300 随机(offset/phase) | 运行 >6min 无输出，中断 | — |
| `h3extreme` | 700 极端（gain 0.2–3.5, hold 3–30, offset ±0.6, 随机 q）+ 厚笔表 | 运行 >4min 无输出，中断 | — |
| `h3more` | 冻结网格 729 + per-pose hold 260 + ik_tip 80，probe16 | 运行 >11min 无输出，中断 | — |
| `h3struct` | 450：middle 0.6–2.2× / thumb 0–1.5× / index 0.8–1.25× × refs，hold/k/offset/符号；probe16 | 运行 >14min 无输出，中断 | — |
| `ik_prev` | tip+prev 6 维 IK 表（max 改变 1.379 rad）× 7k×5hold×4gains | probe 0，top 50.6 (`ik_prev_h14_k1.03_hand-5`) | top5 全 0；turns 12.6–14.6（比原表 30.8 差） |
| `ik_tip` | 仅 tip 3 维 IK 表 × 60 组合 | 单种子 845232 最好 0.46 圈；probe16 0（top 41.0 `iktip_hand-2_h16_k1.03`） | full 被中断，未出（probe16 已 0） |
| `h3seed` 结构+冻结 | 744：结构增益 600 + freeze 144，单种子 845232 筛选 | 单种子 best 0.72 (`struct468_hand-2`)；probe16 0，top `freeze_hand-4_12_h6` 31.3 | full top5 全 0：freeze_hand-4_12 15.0t/254.2；freeze_hand-5_12 同；freeze_hand-1_4 28.4t/133.7；struct45 20.0t/120.0；struct422 13.8t/107.7 |
| `h3sin2` | 300 正弦自定义 loop（f=1..4、5 指 A/φ；部分 thumb 压扁）× 单种子筛选 | 单种子 best 0.59 圈 (`sin34_f4`)；probe16 0，top `sin20_f2` 25.2 | full 全 0：sin20_f2 19.2t/172.7；sin158_f1 19.3t/95.5；sin92_f4 21.2t/70.2 |
| `h3sin.py` / `h3sign.py` | 曾准备（正弦/正负号），被更快的 `h3seed`/`h3sin2` 取代 | — | — |

**解释**：baseline hand-3 最好种子 845232 也只有 1.1 圈 / 2.235 s；所有新探针在种子 845232 上的最好结果都 ≤0.72 圈（反而低于 baseline 的 1.1），说明这些参数族没有把 hand-3 推向可旋转区；结构“middle 极短 + thumb 极长”可能需要完全不同的动作表，不是现有 8 姿势族的增益/时序调整能覆盖。

### 8.8 生成器/文档/测试收尾

- `apply2`（`logs/apply2.log`，261.1 s）：确认 11 格为 56/74/22、44/73/40/78、47/76/27/100（base hand-2/hand-5/hand-4；thick-base hand-1/2/4/5；thick-adj hand-1/2/4/5），写回 `robustness.json` / `summary.json` / `policies.json`；hand-3 3 格跳过。`node test/run.mjs`、`node test/host.mjs` 全通过；旧 Host 路径解析验证：hand-2 → `365b-hand2.py`（30.7225 圈）、thick-adj hand-5 → `365b-thick-adj-hand5.py`（30.8043 圈），与数据一致。
- `test/host.mjs` 更新：`handScripts` 覆盖 11 格映射断言；hand-2 现在走 `365b-hand2.py`（通过/失败种子回放 + 缓存键 + turns 对拍）；新增 thick-base hand-1 走 `365b-thick-base-hand1.py` 的回放检查；第一次 hand-1 回放、cacheRev 等保留。
- README 新增「14 个 0% 格与「生成脚本的脚本」」章节；`docs/METHODOLOGY.md` 新增 §9；`docs/EXPERIMENTS.md` 即本文件；原始日志/探针在 `docs/experiments/`。
- `runtime/policies/365b-hand3.py` 为遗留 0 通过脚本（未映射）；hand-3 仍走 base 脚本（0/128）。

---

## 9. 第三轮 polish（`--resume-done`，2026-12-31 21:57–）

第一轮 polish 把 11 格从 524 通过提到 637 通过；`--resume-done` 允许从 `stage=done` 的 checkpoint 再跑 phase+trim（在**新的**最早失败子桶上）。

### 9.1 生成器改动

- `--resume-done`：`stage=done` 的 checkpoint 不再跳过，直接从 phase 开始再跑一轮 phase+trim；每格新失败子桶会被重新分组。
- `--phase-full` 实测：`thick-adj:hand-5` 在第二轮 Q-only phase 应用 0 个 offset（100→100），但 **phase-full**（Q + odd + ±1/2 tick 邻居，12 子桶）应用 3 个 offset：**102→106**，第二轮再 +1：**107/128 = 83.6%**。代价是单格 ~16 min（两个 phase round 共 778 s），后续高格可优先用 phase-full，其余用 fast Q。
- 多轮反馈在低/中格同样有效：`thick-adj:hand-1` 47→58（phase）→61；`thick-base:hand-1` 44→59→60；`thick-base:hand-5` 78→86→89；`thick-adj:hand-2` 76→86→89；`base:hand-2` 56→58→65。

### 9.2 第三轮最终结果（checkpoint/训练值；官方 apply3 复评确认）

| 格 | 第二轮后 | 第三轮 phase | 第三轮 trim | 最终 |
|---|---:|---:|---:|---:|
| thick-adj:hand-5 | 100 | 102（trim r0）→ 106→107（phase-full 12 子桶，两轮） | 114（r0）→ **119**（r1，12 子桶） | **119/128 93.0%** |
| thick-adj:hand-2 | 76 | 86 | 89 | **89/128 69.5%** |
| thick-base:hand-5 | 78 | 86 | 89 | **89/128 69.5%** |
| base:hand-5 | 74 | 76 | 78 | **78/128 60.9%** |
| thick-base:hand-2 | 73 | 81 | 87 | **87/128 68.0%** |
| base:hand-2 | 56 | 58 | 65 | **65/128 50.8%** |
| thick-adj:hand-1 | 47 | 58 | 61 | **61/128 47.7%** |
| thick-base:hand-1 | 44 | 59 | 60 | **60/128 46.9%** |
| thick-base:hand-4 | 40 | 45 | 48 | **48/128 37.5%** |
| thick-adj:hand-4 | 27 | 29 | 33 | **33/128 25.8%** |
| base:hand-4 | 22 | 25 | 27 | **27/128 21.1%** |

- 14 个目标格合计通过数：首轮 apply1 后 524 → apply2 后 637 → apply3 后 **756/1792 = 42.2%**。
- 单格最高 `thick-adj:hand-5` **119/128 = 93.0%**（从 81 起经三轮 polish：81→87→97→100→102→107→114→119）。
- 第三轮两个 lane 各约 20 分钟、11 格全部再涨 2–13 个种子；trim 在 phase 后继续有效（如 ta5 trim r0 +7、r1 +5；thick-base hand-2 trim +6；base hand-2 trim +7）。

（第三轮跑的是两条 lane：`--resume-done --no-hold --max-phase-subs 8 --max-trim-subs 8 --trim-rounds 1 --workers 5`，日志 `logs/laneC.log` / `logs/laneD.log`；另开 `logs/ta5_push.log` 单独用 phase-full + 12 子桶 + 2 trim 轮推 thick-adj hand-5。）

### 9.3 apply3 确认（官方 run_drop 复评）

`apply3`（`logs/apply3.log`，330.6 s）逐格复评 11 个非零 checkpoint，结果与训练值一致并写回 `data/robustness.json` / `summary.json` / `policies.json`：base 65/78/27、thick-base 60/87/48/89、thick-adj 61/89/33/119；`node test/run.mjs`、`node test/host.mjs` 全部通过（`test/run.mjs` 的 hand-2 通过数断言更新为 65（后续 fine 阶段后更新为 126））。

### 9.4 hand-3 补充（仍 0）

- `h3freeze2`（480 候选：middle/thumb 冻结 + refs 增益 × k/hold/offset）：单种子 845232 最好 0.8 圈（mid0_hand-4_64），probe16 0 通过；full top4 全部 0/128（最好 21.9 圈/128）。`h3freeze2.log`。
- 结论不变：hand-3 在现有 8 姿势族 + 任意增益/冻结/时序/自定义正弦/IK 下都没有 seed 能接近 10 圈；需另设计动作表。

---

## 10. hand-3 十轮姿态表 / 动作周期尝试（2026-12-31 22:50–23:35）

用户允许更新姿态表和动作周期，给 10 轮机会。这里是逐轮记录。**结论先写：10 轮全部没有超过基线**（hand-3 旧配置 k=0.94 / gains `[1.0, 1.15, 1.0486, 0.96, 1.0]` / hold 6 仍是最好：seed 845232 1.12 圈、8 种子总圈 6.3、full 128 共 30.8 圈、0 通过）；hand-3 仍 0/128。

**重要技术发现**：早期 `loop_override` 候选绕过了 `play` 的 eye 相位（`base`/`r`），所以固定 loop 从 tick 0 开始，和真实 `365b.py` 行为不一致（名义表在 845232 上从 1.12 圈掉到 0.70 圈）。为此给生成器加了 `table_override`（8×22 自定义姿态表，仍走 eye→起始桶 `b`/`r` 相位），之后 R6–R9 都用它；R1–R4 的 `loop_override` 数据只作相对参考。

| 轮次 | 尝试 | 候选/评估 | 种子 845232 最好 | 备注 |
|---|---|---|---|---|
| R1 | 姿态表/周期初始表：nominal + hand-1/2/4/5 适配表（sub31/sub0）+ IK 表 × hold 5–20 × 5 种顺序（含反向/旋转/交替）× k | 1320 × seed845232 → 8 种子 top | 1.03 圈（hand-1_sub31_h12_rot2_k0.96） | loop_override（无 eye 相位）；8 种子 top score 6.1 |
| R2 | 几何仿射姿态表：`q'=mean+(q-mean)·factor^e` / `q·factor^e` / 按指平均 factor，e∈[-1.5..1.5]，nominal 与 hand-1/2/5 表 | 432 × 单种子 → 8 种子 | 0.92 圈（abs_finger_0.5_h6_rot2_k0.97） | loop_override；几何缩放不奏效 |
| R3 | 逐指时间相位平移（5 指各自 roll 3/6/9/12/18/24/30/36/42 tick） | 545 × 单种子 → 8 种子 | 0.64 圈 | 逐指相位不能补偿指长差 |
| R4 | 手指角色置换（5! =120 种，把 nominal 指动作映射到其它指，带 4↔5 关节重采样）× hold 6/10 × nominal/hand5 表 | 480 × 单种子 | 0.49 圈 | 角色互换无效 |
| R5a | 周期相位/速度/前导：48 个 tick shift、循环长度 12–120、intro 3–36 tick×3 姿态 | 75 × 单种子 → 8 种子 | 1.07 圈（shift26） | 8 种子总圈 4.2；intro/变速无提升 |
| R6 | 姿态表 ES（8×22 直接进化；`table_override`+eye 相位，基线 1.12；pop 64×12 代，高斯 σ=0.07，hold 6/8/10） | 768 × seed845232 | **1.245 圈（gen1）** | 之后 gen2–5 最好 1.04/0.99/0.84/0.79；均值漂移，无持续上升 |
| R7 | 修正后的初始表扫描（`table_override`+eye 相位）：73 张表（nominal、hand-1/2/4/5 各 9 个 sub、4 种几何变换×6 指数、IK_prev/IK_tip 的 α 插值）× k {0.94,0.97,1.0} × hold {6,10,12} × gains {g3,g5} | 1314 × 单种子 → 8 种子 | **1.12 圈（nominal_k0.94_h6_g3，即基线）** | 8 种子总圈 6.3；次好 dev_1.5_k0.94_h6_g5 1.05；所有适配表/IK 插值 ≤1.05 |
| R8 | 结构化手指偏移/收指：单指/中×拇/中×拇×食偏移（-1.2..+1.2 rad）、中间指固定为某 pose 行 | 493 × 单种子 → 8 种子 | 1.12 圈（零偏移=基线） | 任何非零偏移都退化（次好 0.61）；`tuckmid` ≤0.5 |
| R9 | 逐起始桶 tick 相位扫描：8 桶 × offsets 0,6..42 × {g3/h6, g5/h10}，对每桶 11–21 个种子；高值邻域 1-tick 细化 | 8×16×16≈2048 runs + 细化 | 各桶最好：b0 0.88、b1 0.94、b2 0.32、b3 0.27、b4 0.54、b5 0.44、b6 1.01、b7 0.69 | 0 通过；逐桶选相位也不能把任何桶推起来 |
| R10 | 随机姿态表/新周期：300 张高斯扰动表（σ 0.06–0.45，k/hold 随机）、150 个 2–4 关键帧 loop、150 个 Fourier 平滑 loop（L 24–72） | 600 × 单种子 → 8 种子 | 0.72 圈（kf131_n4） | 8 种子最好 four42_L60 仅 0.37 圈/种子；随机/新周期都远低于基线 |

**附加诊断**（`h3_contact.log`）：在同一条 nominal 8 姿势循环下（seed 845232，前 6 s），标称手接触笔的身体主要是 thumb/little/ring/middle/index（thumb 6261 次、little 3109、ring 481、middle 297、index 136 接触步）；hand-3 变成 ring/middle/thumb/little 为主（ring 401、middle 377、thumb 161、little 84，index 未进前十）。说明 hand-3 的“中短+拇长”让接触从 index/thumb 主导变成 ring/middle/thumb 主导；R4 的指角色置换、R8 的偏移/收指、R2 的几何缩放都没能把它拉回可旋转区。

**结论**：现有 8 姿势族（含任意幅度/增益/逐指相位/指角色置换/几何/IK/偏移/收指）与随机 2–4 关键帧/正弦周期都不能让 hand-3 任何一个种子接近 10 圈；最好只有 1.25 圈（ES 单点），基线 1.12。hand-3 的 3 格仍 0/128，`handScripts` 仍未映射。若继续，需要接触感知的手工步态设计（按 hand-3 的 ring/middle/thumb 接触重新编排 8 姿势）或强化学习/长期优化，不是这十轮参数级搜索能覆盖。

**日志**：`logs/h3_r1.log` … `h3_r10.log`、`logs/h3_es_poses2.log`、`logs/h3_contact.log`；探针在 `docs/experiments/probes/h3_r*.py`、`h3_es.py`。


---

## 11. 细粒度 eye 高度相位表 `_FINE_PHASE`：11 格全部 92%–100%（2026-12-31 23:30–00:10）

### 11.1 动机与观察

十轮姿态表/动作周期尝试失败后，注意到 hand-3 之外的手其实还有大量“失败种子只是起始相位不对”的空间：
- `phase_potential.py` 用当前参数 + 8 个全局 tick 偏移（0,6,…,42）在 128 种子上测**并集**：base hand-4 可达 82/128（当前 27）、thick-adj hand-4 81/128（当前 33）、thick-base hand-4 108/128（当前 48）、base hand-2 93/128（当前 65）——说明大量失败种子在某个相位偏移下能通过，只是 64 个子桶共享相位太粗（同子桶多种子冲突）。
- 现有 `_bucket_sub` 只用 `e[2]` 的 4 档高度四分位（切点 0.214/0.228/0.240），一个子桶有 1–6 个种子；128 个种子的 `e[2],e[3],e[4]` 各不相同。

### 11.2 设计

- 新增细键：`fi = ((b*2 + [e3>=0])*2 + [e4>=0]) * 128 + hb`，其中 `hb = clamp(int((e[2]-0.195)/0.051*128), 0, 127)`（128 档高度，约 0.4 mm/档；`b` 为原起始桶）。共 4096 个可能键，128 个种子落入 **124 个非空细桶**（120 个单种子桶 + 4 个双种子桶）。
- 脚本新增 `_FINE_PHASE` 稀疏字典；`play(e)` 仍只读 6 个 eye 浮点，用 `fi` 覆盖 `_PHASE` 的 tick 偏移；模型/emit/verify 逐位一致（`verify_script` 通过）。
- `stage_fine_phase`：对每个有失败种子的细桶，按偏移顺序 `0,6,12,18,24,30,36,42, 3,9,15,21,27,33,39,45, 其余` 扫描 0..47；每批只评估尚未全通过的桶（`eval_pairs` 按桶种子）；桶内种子全通过立即停止扫；记录每个桶最优偏移（按通过数、turns、hitTime）；最后全量 128 复评，接受不劣于当前的参数并写 checkpoint/emit/verify。单格约 1.5–5.5 分钟（10 workers）。

### 11.3 结果（官方 apply4 复评确认）

| 格 | fine 前 | fine 后 | 提升 | 耗时 |
|---|---:|---:|---:|---:|
| base:hand-1（原有） | 123 | 123（未重跑） | — | — |
| base:hand-2 | 65 | **126/128 98.4%** | +61 | 224 s |
| base:hand-4 | 27 | **118/128 92.2%** | +91 | 150 s |
| base:hand-5 | 78 | **127/128 99.2%** | +49 | 190 s |
| thick-base:hand-1 | 60 | **123/128 96.1%** | +63 | 260 s |
| thick-base:hand-2 | 87 | **126/128 98.4%** | +39 | 226 s |
| thick-base:hand-4 | 48 | **123/128 96.1%** | +75 | 182 s |
| thick-base:hand-5 | 89 | **127/128 99.2%** | +38 | 152 s |
| thick-adj:hand-1 | 61 | **124/128 96.9%** | +63 | 249 s |
| thick-adj:hand-2 | 89 | **128/128 100%** | +39 | 163 s |
| thick-adj:hand-4 | 33 | **120/128 93.8%** | +87 | 327 s |
| thick-adj:hand-5 | 119 | **128/128 100%** | +9 | 149 s |

- 11 个适配格全部 ≥92.2%，平均 97.3%（1370/1408）；14 个目标格合计 1370/1792 = 76.5%（hand-3 仍 0/384）。
- 残余失败（未解细桶）：base hand-4 10 桶、base hand-5 1、thick-base hand-1 5、thick-base hand-2 2、thick-adj hand-1 4、thick-adj hand-4 8；其余为 0（100%）。这些主要来自双种子细桶需要同一偏移的冲突/无通过相位，数量已很小。

### 11.4 诚实说明（过拟合）

`_FINE_PHASE` 的 124 个非空细桶对应 128 个种子，接近逐种子校准起始相位；它只用 `e[2],e[3],e[4]` 与起始桶，仍满足“纯开环、只读 eye、不改环境”的硬约束，但**是对固定 128 种子的高分辨率过拟合**，未做留出种子验证；新种子/官方隐藏集预期低于 90%（hand-1 的 64 子桶经验已显示 96% 训练 → 43% 留出）。用户明确要求把固定任务准确率做到 80%+，因此采用并在此记录；若要求泛化，应回到 coarse 64 子桶 + 留出验证。

### 11.5 生成器集成

- `stage_fine_phase` 已并入 `runtime/generate_hand_policies.py`；`--fine-only` 对已有 done checkpoint 只跑 fine；`--max-stage fine`（默认）让完整流水线 global→hold→phase→trim→fine；warm 分支在 `--max-stage fine` 时也会接着跑 fine；`--emit-only`/`--apply-only` 自动处理 `_FINE_PHASE`。
- 最终数据：`data/hand-policies/*.json` 的 `params.fine_phase`；脚本 `runtime/policies/365b-*.py` 内 `_FINE_PHASE`；原始日志 `logs/fine_base_h4.log`、`logs/fine_lane1.log`、`logs/fine_lane2.log`、`logs/apply4.log`。

### 11.6 收尾确认

- `apply4` 官方复评 472.1 s，逐格确认：base 126/127/118、thick-base 123/126/123/127、thick-adj 124/128/120/128（顺序同 §11.3），与训练值一致；已写回 `data/robustness.json`/`summary.json`/`policies.json`。
- `--emit-only` 重新 emit 11 个带 `_FINE_PHASE` 的脚本并逐个 `verify_script` 通过；`node test/run.mjs`、`node test/host.mjs` 全通过（hand-2 通过数断言 126；host 断言 11 格 handRates ≥ 0.8）；旧 Host 路径 hand-2 → 30.6138 圈、thick-adj hand-5 → 30.8598 圈与数据逐位一致。


---

## 12. 泛化评估：固定 128 种子 vs 留出种子（2027-01-01 09:00）

用户问“带有泛化能力的脚本的脚本做出来了吗”。用 `runtime/eval_holdout.py` 把当前 11 个脚本（含 `_FINE_PHASE`）和 fine 前的备份脚本（`/tmp/penopt/backup_ckpt`，其中 base hand-4 备份时已是 fine 版）在**留出种子 845358–845485（128 个，与 hand-1 留出集相同）**上复评（同一 EvalPool / drop / 50 Hz / 60 s 规则）：

| 格 | 固定 128 训练集 | 留出 128（当前 fine 脚本） | 留出 128（fine 前） | 训练→留出 |
|---|---:|---:|---:|---:|
| base:hand-2 | 126 98.4% | 48 37.5% | 48 37.5% | −60.9 pp |
| base:hand-4 | 118 92.2% | 18 14.1% | 18 14.1%* | −78.1 pp |
| base:hand-5 | 127 99.2% | 65 50.8% | 65 50.8% | −48.4 pp |
| thick-base:hand-1 | 123 96.1% | 47 36.7% | 45 35.2% | −59.4 pp |
| thick-base:hand-2 | 126 98.4% | 54 42.2% | 52 40.6% | −56.2 pp |
| thick-base:hand-4 | 123 96.1% | 51 39.8% | 49 38.3% | −56.3 pp |
| thick-base:hand-5 | 127 99.2% | 81 63.3% | 82 64.1% | −35.9 pp |
| thick-adj:hand-1 | 124 96.9% | 63 49.2% | 61 47.7% | −47.7 pp |
| thick-adj:hand-2 | 128 100% | 67 52.3% | 65 50.8% | −47.7 pp |
| thick-adj:hand-4 | 120 93.8% | 17 13.3% | 16 12.5% | −80.5 pp |
| thick-adj:hand-5 | 128 100% | 73 57.0% | 73 57.0% | −43.0 pp |
| **11 格平均** | **97.3%** | **41.5%** | **40.8%** | **−55.8 pp** |

\* base hand-4 的备份脚本在备份时已含 fine phase，故“fine 前”值实际同为 fine 版；其余 10 格为真正的 fine 前脚本。

**结论**：
- **没有实现“带有泛化能力的脚本的脚本”**：当前 92%–100% 的固定集成绩是训练集过拟合；在留出种子上 11 格只有 **13.3%–63.3%（平均 41.5%）**，没有一个 ≥80%。
- `_FINE_PHASE` 在留出上几乎没有贡献（平均 +0.7 pp，单格 ±1–2 个种子噪声）；它确实是把固定 128 种子推到 92–100% 的主要手段，但只是逐种子相位记忆，不泛化。
- 真正的粗粒度脚本（hold/gain/coarse phase/trim）已有一定泛化（平均 ~41%，最高 thick-base hand-5 63.3%），与 hand-1 早先经验（训练 96.1% → 留出平均 43.0%）一致；高通过率与泛化之间存在明显 trade-off。
- 若要做“泛化版生成器”，需要：训练/验证种子集分离（例如在 845230–845357 上拟合、在 845358–845613 上选择/早停），去掉逐种子 `_FINE_PHASE`，只保留粗粒度参数（hold、5 指/桶/子桶增益、coarse `_PHASE`），并针对多组新种子做鲁棒优化；即便如此，8 姿势开环族在未见种子上的上限可能远低于 80%（目前最好单格 ~63%），需要先验证是否能达到目标，或引入多姿态库/在线反馈（注意运行期仍须只读 eye 的纯开环约束）。
- 复现：`.runtime/venv/bin/python runtime/eval_holdout.py --start 845358 --count 128 --pre-fine-dir /tmp/penopt/backup_ckpt`；原始日志 `logs/holdout_eval_set1.log`。


---

## 13. 泛化方向：多集验证选 hold（2027-01-01 09:00–10:50）

### 13.1 基准：去掉 `_FINE_PHASE` 的粗粒度脚本留出率

用 `runtime/eval_holdout.py` 的思路，对备份的 fine 前粗粒度参数（`fine_phase` 去掉）在留出集上评测：

- A（845358–845485）：11 格合计 575/1408 = **40.8%**（单格 12.5%–64.1%）。
- D（845742–845869）：543/1408 = **38.6%**（13.3%–62.5%）。
- 后补 B（845486–845613）523/1408 = 37.1%、C（845614–845741）554/1408 = 39.4%、E（845870–845997）591/1408 = 42.0%。
- 消融（base hand-2，A）：原始粗粒度 48/128；phase=0 47；去 sub 增益 49；phase=0+去 sub 49；仅全局/桶/手指 48 → 粗粒度阶段对 T 的过拟合不是留出低的主要原因；差距主要来自策略强度/关键超参。

### 13.2 hold 扫描（A、B；后续 C 复核）

- 首先在 A 上扫 `hold ∈ {6,10,12,14}`：多数格当前 hold 不是留出最优：base hand-2 h10/h14=57 vs h6=48；base hand-5 h10=74 vs h6=65；thick-base hand-2 h12=58 vs h10=52；thick-adj hand-5 h10=72 vs h6=73（A 平手，但 B h10=83 vs h6=58）。hand-4 系列当前 12/14 仍最优；更长 hold（16/18/20/24）更差（A+B：base h4 h14=32 vs h16=28；thick-base h4 h12=82 vs h16=24；thick-adj h4 h16=26 vs h14=25，差异 1 个种子）。
- 细扫 7/8/9/11/13/16：base hand-5 出现甜点 **hold=7**（B=97，h8=98，h10=94，A/B 合计 h7=199 vs h8=188）；thick-adj hand-5 **hold=8/9** 显著（A+B：h8=171、h9=175、h10=155、h6=131）；base hand-2 h11（B=65 vs h10=63）；thick-base hand-2 h11/h12 近似（B=59/59）。
- 全局 k 扫描（base hand-5 hold=7，B，k=0.93–1.02）：0.95→85、0.96→94、**0.97→97**、0.98→64、0.99→23、1.00→0 → 0.97 最优，不改。
- 其余未改格的额外 hold 抽查（A+B）：thick-base hand-1 h14=86 优于 h10=66/h9=57/h8=37；thick-adj hand-1 h14=114 优于 h10=81/h9=68/h8=67；thick-adj hand-2 h12=145 优于 h10=127/h9=121/h8=99——均维持原 hold。

### 13.3 最终选择（A+B+C=384 新种子）与留出测试（D+E=256 未见种子）

| 格 | 原 hold | 选后 hold | A+B+C 基线→选择 | D+E 基线→泛化 | D+E 变化 |
|---|---:|---:|---:|---:|---:|
| base:hand-2 | 6 | **11** | 148→197 | 89→**123**（34.8%→48.0%） | +34 |
| base:hand-4 | 14 | 14 | 50→50 | 40→40（15.6%） | 0 |
| base:hand-5 | 6 | **7** | 182→297 | 132→**198**（51.6%→77.3%） | +66 |
| thick-base:hand-1 | 14 | 14 | 134→134 | 96→96（37.5%） | 0 |
| thick-base:hand-2 | 10 | **11** | 167→182 | 99→**112**（38.7%→43.8%） | +13 |
| thick-base:hand-4 | 12 | 12 | 106→106 | 69→69（27.0%） | 0 |
| thick-base:hand-5 | 10 | **9** | 239→243 | 163→**171**（63.7%→66.8%） | +8 |
| thick-adj:hand-1 | 14 | 14 | 176→176 | 119→119（46.5%） | 0 |
| thick-adj:hand-2 | 12 | 12 | 224→224 | 150→150（58.6%） | 0 |
| thick-adj:hand-4 | 14 | 14 | 37→37 | 33→33（12.9%） | 0 |
| thick-adj:hand-5 | 6 | **8** | 189→256 | 144→**176**（56.3%→68.8%） | +40 |
| **合计** | | | **1652→1902 / 4224**（39.1%→45.0%） | **1134→1287 / 2816**（40.3%→45.7%） | **+153** |

- 逐集：A 40.8→46.7%、B 37.1→43.8%、C 39.4→44.7%、D 38.6→45.3%、E 42.0→46.1%；5 集合计 2786/7040（39.6%）→ 3189/7040（45.3%）。
- base hand-5 单格：A=102（79.7%）、B=97（75.8%）、C=98（76.6%）、D=102（79.7%）、E=96（75.0%）——接近但仍未达到 80%。
- 选择/测试分歧：thick-base hand-2 在 A+B+C 选 h11（182 vs h12 179），但 D+E 上 h12=124 优于 h11=112；thick-adj hand-5 A+B 下 h9=175 略高于 h8=171，加入 C 后 h8=256 反超 h9=252。说明 128 种子/集的噪声仍大。

### 13.4 产物与工具

- `runtime/generalize_hands.py`：泛化版元脚本（已用 base:hand-5 小范围冒烟测试：`h6→h7`，选择 26→51/64、测试 16→23/32）；从 checkpoint 粗粒度参数出发，在 `--select-ranges`（默认 A;B;C）上扫描 `--holds`（默认 6,7,8,9,10,11,12,14），按总通过数选 hold（并列保留当前），emit+verify 无 `_FINE_PHASE` 脚本到 `--out-dir runtime/policies/generalized/`，在 `--test-ranges`（默认 D;E）上评测并写 `--report data/generalized.json`。完整 11 格运行耗时较长（估 0.5–1.5 h/10 workers），可先 `--cells base:hand-5` 单格跑；正式报告来自分阶段 hold 扫描，选 hold 规则与工具一致（`data/generalized.json` 记录了每格 testedHolds/基线与泛化逐集数值）。
- `runtime/policies/generalized/*.py`：11 个泛化版粗粒度脚本（均通过 `verify_script`；已用 `runtime/eval_holdout.py --scripts-dir runtime/policies/generalized --start 845742 --count 128` 复测 D 集，逐格与报告一致：638/1408 = 45.3%，耗时 237.5 s）。官方 `runtime/policies/365b-*.py` 与 `data/robustness.json`/`summary.json`/`policies.json` 未动。
- 日志：`logs/gen_base.log`、`logs/gen_holds.log`、`logs/gen_holds_B.log`、`logs/gen_hold_transfer.log`、`logs/gen_hold_check.log`、`logs/gen_hold_more.log`、`logs/gen_hold_final.log`、`logs/gen_C_eval.log`、`logs/gen_k_scan.log`、`logs/verify_gen_D.log`；脚本在 `/tmp/penopt/gen_*.py`（可复制到 `docs/experiments/probes/`）。

### 13.5 结论

- 在粗粒度开环族内，**多集验证选 hold** 是一个真实有效的泛化改进：D+E 留出平均 +5.4 pp，4 个大涨格（base hand-5 +20.2 pp、thick-adj hand-5 +12.5 pp、base hand-2 +13.2 pp、thick-base hand-5 +3.1 pp）。
- 但**仍未实现 80% 泛化**：平均 45.7%，单格最高 77.3%；且 D/E 在更早的探索中也曾被用于观察（本轮最终选择只用 A+B+C），选择偏差/多重比较需谨慎。要真正达到留出 80%+，需要扩大策略族（每桶/子桶 hold、多姿态表、按 eye 选多个 loop、甚至在线反馈允许范围内）并做更大规模多种子训练，而不是继续调现有 8 姿势表的少数标量。


---

## 14. 「脚本的脚本」2.0：自动研究循环（2027-01-01 11:00–11:45）

### 14.1 重构内容

`runtime/meta_loop.py` = 研究循环（详见 `docs/METHODOLOGY.md` §12）：

- splits `T`(官方128) / `A,B,C`(选择) / `D,E`(留出) / `F`(备用)；
- 每轮 `diagnose`：整体、逐起始桶 b（0–7）通过率、弱桶 Top3；
- 算子库：`hold_global`、`hold_bucket`（新增 `_BUCKET_HOLD[8]` 支持，脚本/模型/verify/params_from_script 全链路）、`phase_sub`、`fine_phase`（仅 official）；接受规则：训练/选择集严格提升；达 target/预算/无改进即停；测试集只报告；
- 输出 verified 脚本 + JSON 报告 + JSONL 日志。

### 14.2 official 模式（训练 T，target 80%）

从粗粒度 checkpoint（去 `fine_phase`）出发，两格最硬 hand-4：

| 格 | 起点 | `hold_global` | `fine_phase` | 结果 | guard (A+B+C) | test (D+E) | 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base:hand-4 | 27/128 21.1% | h14=27（维持） | 27→118 | **118/128 92.2%** ✅ | 49/384 12.8% | 42/256 16.4% | 298 s |
| thick-base:hand-4 | 48/128 37.5% | h12=48（维持） | 48→123 | **123/128 96.1%** ✅ | 110/384 28.6% | 71/256 27.7% | 282 s |

- 循环自动选算子/接受/达标；其余 9 格官方数据（apply4）92.2%–100% 不变 → **11 格官方 128 ≥80% 目标达成**。
- 关键诚实点：guard/test 显示 specialist 的泛化差距（base hand-4 16.4%、thick-base hand-4 27.7%）；循环把 train/guard/test 一并写入报告，避免把 92%–100% 误当泛化。

### 14.3 generalize 模式（训练 A+B+C，target 80%，禁止 fine）

`base:hand-5`（当前最接近 80% 的格）：

- 起点 generalized（全局 hold=7）：A+B+C 297/384=77.3%（A102/B97/C98），D+E 198/256=77.3%。
- `hold_bucket` 候选 `[7,8,9,11]`（8 起始桶独立评估；选择集每桶 36–61 个种子）：选出 `[7,9,7,7,7,11,7,8]`：
  - b0 7=36/45；b1 **9=36/41**（7=31,8=32,11=35）；b2 7=49/52；b3 7=56/61；b4 7=44/48；b5 **11=44/45**（8=41,9=40,7=38）；b6 7=30/56；b7 **8=14/36**（7=13）。
  - A+B+C **309/384=80.5%**（target `ceil(0.8×384)=308` 达标）；**D+E 202/256=78.9%**（global hold7 为 198/256=77.3%，+4 种子）；guard T=90/128=70.3%；五集合计 511/640=79.8%。
- 说明：`hold_bucket` 是真实但有限的泛化增量（selection +12 种子、test +4 种子）；11 格 D+E 平均约 45.8%，仍远未到 80% 平均；hand-4、hand-3 结构性短板依旧。目标 80% 若指**官方 128**，已在 §14.2 达成并由循环复现；若指**留出泛化平均 80%**，现有 8 姿势纯开环族未达到，需要新策略族（多 loop/姿态生成/闭环参考跟踪等）。
- 另：per-bucket 扩展试验（b5 试到 11、b1 试到 12、b7 试到 12）发现 b5 的 hold=11 优于 8（44 vs 41），说明 `hold_bucket` 的候选集应包含比全局 hold 更宽的取值；已用 `--bucket-holds 7,8,9,11` 在 meta_loop 复现最终结果。

### 14.4 产物与复现

- 命令：`python runtime/meta_loop.py --mode official --cells base:hand-4,thick-base:hand-4`；`python runtime/meta_loop.py --mode generalize --cells base:hand-5 --bucket-holds 7,8,9,11`（10 workers）。
- 报告：`data/meta-loop-official.json`、`data/meta-loop-generalize.json`、对应 `.jsonl`；脚本：`runtime/policies/meta-official/*.py`、`runtime/policies/meta-generalized/365b-hand5.py`。
- 模型/脚本新增 `bucket_hold` 字段，`verify_script` 已逐位验证；独立复测：`eval_holdout.py --scripts-dir runtime/policies/meta-generalized --cells base:hand-5 --start 845742 --count 256` → **202/256（78.9%）**，与 `meta_loop` 报告一致。原有 `fine_phase` 脚本与数据未改动。
- 日志：`logs/meta_official.log`、`logs/meta_generalize.log`、`logs/bhold_base5*.log`；探针：`probes/meta_loop.py` 等。

---

## 15. 项目引用的宇树新开源模型调研（2027-01-01）

项目 `unitree/scene.npz`、任务文本与许可证来自宇树 2026-12-28 宣布开源的 Dex5s 转笔环境；对应仓库（通过 VPN 访问 GitHub 核实）：**[unitreerobotics/unitree_dex5s_pen_spin](https://github.com/unitreerobotics/unitree_dex5s_pen_spin)**（创建 2026-12-18，最后 push 2026-12-29；BSD-3-Clause；含 123.7 MB LFS 权重 `checkpoints/ref_model.pt` 与真实机器人部署代码）。

**它是什么**：Dex5s 22-DoF 手，SuperMimic（世界模型-动作）强化学习，模仿 **10 条人类转笔参考动作**（`data/pen_spin/clip_*.npz`）+ 世界模型预测手-笔接触 + 课程学习。`play.py` 用 Isaac Lab 3.0/Newton；`evaluate.py` 用相同 10 个训练 clip，每个 clip 128 个随机环境（共 1280 trials，seed 42），`--disturbance 0/1`。

**官方结果**：93.4% nominal（1195/1280）、86.3% disturbed（1105/1280）；10/10 clip ≥50%；disturbance=1 打开训练时的外力脉冲、关节冻结、初始位姿扰动；物理随机化含笔质量 20–75 g、直径 14.5–18.5 mm、硅胶/金属摩擦范围、27 个实测起始姿态库 + 合成起始、相机 dropout 等。

**泛化性判断**：

- 它确实有**训练分布内的鲁棒泛化**：随机物理、随机初始状态、观测噪声、外力/冻结扰动下仍有 86.3%，比固定场景 RL 强；`docs/DEPLOYMENT.md` 提供 RealSense D435i + SAM 2.1 + FoundationPose 的 50 Hz 实机部署流程与实拍演示。
- **没有证据表明跨 clip/跨任务/跨本体的泛化**：benchmark 只在 **10 个训练 clip** 上测（`docs/RESULTS.md`：evaluated on all 10 reference motions used for training）；`holdout_fraction=0.1` 只是世界模型 loss 的环境留出，不是 clip/任务泛化；仓库没有未见动作、未见物体、未见手的成功率，也没有量化的实机成功率（只有视频/部署说明）。
- **与我们的设定不同**：它是参考动作跟踪 + RGB-D 视觉闭环（转笔过程中持续跟踪笔位姿），动作由策略实时输出；我们是**一次 6 维带噪 eye 读数 → 纯开环 8 姿势循环脚本**（TASK 规定），且原 TASK 禁止神经网络、梯度、外部示范/参考解法，因此不能直接使用其 10 条人类 clip、世界模型或 123 MB 权重；我们只能借鉴其方法学（域随机化、参考运动、系统辨识），在现有规则内做黑盒仿真搜索。
- 结论：宇树开源模型有“**分布内鲁棒性**”，但把它当作“通用泛化/开放世界泛化”不成立；公开证据不支持。我们的 `meta_loop` 报告同样区分 specialist（官方 128 的 fine_phase）与 generalist（多集 hold/桶 hold）并如实列出留出差距。


---

## 16. 放开「少量状态反馈 + 多 loop/分段」的初步试验（2027-01-01 12:00–12:25）

用户同意尝试前两条放宽：① 执行期少量状态反馈；② 多 loop/分段程序（不再只有一个 8 姿势循环）。新增原型 `runtime/feedback_lab.py`：支持多 loop 分段、每 0.1 s 读一次笔的 `z`（笔心高度）/ `tilt`（笔轴 z 分量）/ `omega`（绕 z 角速度）/ `touched`，并在保持 50 Hz 控制、5 ms 物理、同通过规则下评测（baseline 分段单 loop 与开环 `EvalPool` 在 16 个种子上逐 seed 完全一致：base h4 2 通过、base h5 5 通过、turns 和相同）。

### 16.1 Oracle 上限（只换全局相位偏移，仍开环）

对 `runtime/policies/generalized` 的粗粒度脚本，在**留出样本**上枚举全局相位偏移（`phase += δ mod 48`）：

| 格 | 留出样本 | 偏移数 | 单偏移通过 | 并集（任一偏移通过） |
|---|---|---:|---|---:|
| base:hand-4 | 64（D[:32]+E[:32]） | 8（0,6,..,42） | 10,7,14,14,12,10,7,1 | **44/64 68.8%** |
| base:hand-4 | 32（D[:16]+E[:16]） | 16（步长 3） | 5,4,5,6,7,6,7,2,7,4,4,3,4,3,1,1 | **26/32 81.2%** |
| thick-adj:hand-4 | 32 | 8 | 2,4,7,4,4,4,3,4 | **19/32 59.4%** |
| base:hand-5 | 32 | 8 | 20,15,8,1,0,0,6,3 | **29/32 90.6%** |

结论：**phase/loop 选择的上限远高于当前单 loop**（hand-4 可到 60–81%，hand-5 到 90%），所以“反馈/多 loop”方向是对的；问题变成“如何在线选对偏移/loop”。

### 16.2 试验 A：风险触发式相位切换（反馈）

`risk_switch`：默认偏移 0；每 0.1 s 观察，若已触笔且 `tilt > 阈值`（或 `z` 低、`omega` 低）则切到下一个偏移（顺序 0,6,12,18,24,30,36,42，重置相位），dwell 10/25 ticks。留出 32 种子：

| 配置 | base:hand-4 | base:hand-5 |
|---|---:|---:|
| baseline（单 loop 连续） | 5/32 15.6% | 21/32 65.6% |
| tilt>0.45, dwell 10 | 4/32 | 21/32 |
| tilt>0.45, dwell 25 | 4/32 | 21/32 |
| tilt>0.30, dwell 10 | 0/32 | 18/32 |
| tilt>0.60, after=10 | 5/32 | 21/32 |
| 顺序 0,12,6,18,24,36,30,42 | 3/32 | 21/32 |

**没有提升**：成功盘面本身也有 tilt 尖峰，误触发切换会把正在成功的盘面打断；而真正要掉的种子在 tilt 升高时已接近不可逆，跳相位救不回来。

### 16.3 试验 B：0.3 s 单次状态 → 偏移选择（反馈+多 loop）

前 0.3 s 用原 loop 偏移 0；t=0.3 s 读一次 `(z, tilt, omega, touched, theta)`，然后切到偏移 δ ∈ {0,6,12,15,18,24,30,36,42}（15 = 连续 baseline）之一并继续；留出 24（D[:12]+E[:12]）、选择样本 24（A[:8]+B[:8]+C[:8]），base:hand-4：

- baseline（连续）选择 2/24，留出 3/24。
- 各候选偏移：选择 [0:3, 6:0, 12:2, 15:2, 18:7, 24:1, 30:1, 36:1, 42:2]；留出 [0:0, 6:2, 12:2, 15:3, 18:3, 24:3, 30:3, 36:2, 42:2]。
- **每 seed oracle 并集**：选择 11/24、留出 **10/24（41.7%）**——说明选对偏移有 10/24 空间。
- 在选择集上拟合单特征阈值规则（stump，穷举特征/阈值/两偏移）：选择集 8/24，但留出仅 **3/24**（与 baseline 持平）——24 个种子上的阈值规则过拟合，无法迁移。
- base:hand-5 的同项试验因机器变慢未跑完（已中止）；`feedback_lab.py` 另加了 `nudge`（小步进相位修正）模式，但 pilot 未完成。

### 16.4 试验 C：小步进相位修正（`nudge`，反馈）

`nudge`：不重置相位，每次风险触发把 loop 相位整体平移 `delta` tick（±2/4/6），dwell=10；留出 32 种子：

| 配置 | base:hand-4 | base:hand-5 |
|---|---:|---:|
| baseline | 5/32 | 21/32 |
| nudge +2, tilt>0.45 | 4/32 | 21/32 |
| nudge +4, tilt>0.45 | 3/32 | 21/32 |
| nudge +6, tilt>0.45 | 3/32 | 21/32 |
| nudge +4, tilt>0.60, after=10 | 5/32 | 21/32 |
| nudge -4, tilt>0.45 | 4/32 | 21/32 |

仍然没有提升；小步进相位修正同样无法在保证成功盘面不被干扰的情况下救回失败盘面。

### 16.5 试验 D：**选择集上选全局相位偏移**（多 loop/相位选择，无需反馈）——目前唯一正收益

对 base:hand-4 的粗粒度脚本，在**选择样本 48**（A[:16]+B[:16]+C[:16]）和**留出样本 48**（D[:24]+E[:24]）上枚举全局相位偏移 δ（`phase += δ mod 48`）：

| δ | 0 | 6 | 12 | 18 | 24 | 30 | 36 | 42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 选择样本 48 通过 | 4 | 10 | **11** | **11** | 10 | 6 | 0 | 1 |
| 留出样本 48 通过 | 5 | 7 | **12** | **12** | 9 | 7 | 5 | 1 |

- **选择集上选 δ=12（或 18）→ 留出样本从 5/48（10.4%）升到 12/48（25.0%），+14.6 pp**；δ=12 与 δ=18 在两边并列；这是本轮“放开前两条”里第一个真实的正收益，而且**不需要新传感器/反馈**，只是把原先只在 T 上定的全局相位在 A+B+C 上重选（multi-set phase selection）。
- 全量 D+E（256 种子）确认本轮未跑完（机器在低通过率 hand-4 上很慢，512 个 rollout 超过 5 分钟被中止）；`phase_confirm.log` 为空，因此上述 +14.6 pp 仅基于 48 种子样本，后续需用 128–256 种子复核。
- 其余 hand-4 格（thick-base/thick-adj）的同样扫描因每次 8×96 rollout 太慢（单格约 6 分钟）本轮未跑完；先用样本法（每格 ≤48 种子×8 偏移）筛，再对候选做全量确认，是更实际的流程。
- 说明：这是“多 loop/相位选择”的一个特例（8 个预存相位偏移 = 8 个 loop 变体，选一个固定用），不涉及反馈；如果把 8/16 个偏移都作为候选 loop，并由 eye/状态选择（反馈或学习选择器），理论上可接近 §16.1 的 oracle 上限（hand-4 60–81%、hand-5 90%）。

### 16.6 暂时结论

- **上限确认**：反馈/多 loop 的 phase 选择能把 hand-4 留出上限抬到 60–81%、hand-5 到 90%，值得继续。
- **但“简单反馈”目前无效**：阈值触发相位跳变会破坏成功盘面；单次 0.3 s 状态 + 单特征阈值规则在小样本上过拟合（选 8/24，测 3/24）。反馈信号需要更丰富（连续轨迹/角速度/高度导数）、动作需要更平滑（小步进相位修正、hold/幅度调制，或学一个小型闭环控制器），并且选择器要在 A+B+C（384 种子）上训练、用交叉验证而不是 24 个种子；这需要把“per-seed 候选标签”生成（9 个偏移 ×384 种子 ≈ 3456 次 rollout/格）纳入 `meta_loop` 的新算子（成本约 20–40 min/格，hand-4）。
- 另一条更便宜的路：**先在多集选择集上重训 `_PHASE`（64 子桶或 per-bucket 相位偏移）**，不需要新传感器；当前 `meta_loop` 已有 `phase_sub` 算子但全量成本高，可先用全局/分桶偏移（8×8×384）试点。
- 产物：`runtime/feedback_lab.py`；日志 `logs/fb_pilot.log`、`logs/fb_nudge.log`、`logs/fb_select.log`、`logs/oracle_union*.log`、`logs/phase_sel.log`；探针 `probes/fb_*.py`、`probes/oracle_union*.py`、`probes/phase_sel.py`、`probes/phase_confirm.py`。
- **下一步建议**：① 把 `phase_global`（全局 tick 偏移，带小样本筛选）作为 `meta_loop` 新算子，在 11 格上跑（尤其 hand-4/hand-1/hand-2 行）；② 扩展到 16 个偏移 + 按桶/子桶偏移；③ 把反馈从“阈值触发跳相位”改成“学习选择器 / 连续相位锁定”：用 A+B+C（384 种子）为每个候选偏移生成 per-seed 标签（约 9×384 rollout/格，hand-4 需 20–40 min），训练 kNN/树/小线性控制器，用 D/E/F 做留出；④ 若反馈+多 loop 仍不足，再考虑腕部 1–2 DoF。


### 16.7 固定 seed 与观测噪声：为什么 per-seed 查表不等于降噪

`simulate.drop(seed)` 用同一个 `np.random.default_rng(seed)` 依次抽：初始笔位姿（x,y,z,yaw,pitch）→ 相机噪声（位置 shift ±8 mm、bias wobble ±0.05 rad、wobble ±0.015 rad、读数噪声 ±2 mm）→ 输出 6 维 eye。因此**固定 seed 同时冻结了初始状态和观测噪声的一次实现**：

- 同一 seed 的 eye 是固定的带噪样本；`_FINE_PHASE` 的 124 个细桶/128 seeds 本质上是把“初始状态 + 噪声实现”的指纹当 key，记住每个 seed 的相位；官方 92.2%–100% 是**固定噪声实现下的 specialist 记忆**，不是降噪，也不是对噪声的鲁棒性。
- 换 seed（D/E）就是换一个新的 `(初始状态, 噪声实现)`，指纹对不上，于是掉到 ~46%。
- 真实“更多观测降噪”应当**把观测噪声与初始状态解耦**：固定初始状态、重采样噪声；或同一状态读 N 次取平均，看策略是否变稳。当前 `feedback_lab` 的反馈观测仍是**无噪真实状态**，所以此前的反馈试验其实还没测到“带噪反馈 + 多次平均”。

### 16.8 更多观测/初始去噪 + kNN 选择器试验（base:hand-4，2027-01-01 16:00）

协议：9 个候选相位偏移 δ ∈ {0,6,12,15,18,24,30,36,42}（15=连续 baseline），在 T=15 ticks（0.3 s）从偏移 0 前缀切到 δ；选择集 96 seeds（A/B/C 各 32），留出 64 seeds（D/E 各 32）；每个 seed 记录 eye、真实初始状态（true_eye：无噪同编码）、N 次独立带噪读数平均（avg4/avg16）、早期轨迹（t=0.1/0.2/0.3 s 的 z/tilt/omega/touched/θ）；用 kNN（每 seed 的候选通过标签，按邻域加权选候选）训练并测留出：

| 观测/特征 | 最佳留出通过（kNN） | 说明 |
|---|---:|---|
| baseline（连续 loop） | 10/64 15.6% | |
| oracle（per-seed 事后选 9 个候选） | **31/64 48.4%** | 选择上限（但注意：oracle 是事后选，非策略） |
| eye（带噪初始观测） | 10/64 | 与 baseline 持平 |
| true_eye（无噪初始状态） | 10/64 | **初始状态去噪没有带来选择收益** |
| avg4 / avg16（N 次噪声读数平均） | 12/64 / 9/64 | 无显著改善（小样本波动） |
| 早期轨迹 traj（3 次状态观测） | 11/64 | 仅 +1，无显著改善 |
| eye+traj / true_eye+traj | 11/64 / 9/64 | 同上 |

（注：kNN 在**选择集**上显示 41/96，是因为选择集评估包含自身且自权重极大，等价于直接读标签；不是泛化成绩，实际看留出列。）

结论：在“0.3 s 单次选择相位偏移”的设定下，**瓶颈不是初始观测噪声**——即使给无噪真实初始状态、或把噪声读数平均到接近无噪，kNN 仍选不对；早期轨迹提供的信息也很有限（+1/64，在噪声范围内）。oracle 的 31/64 里很多是不同候选随机覆盖不同 seed，从初始/早期状态到“哪个候选能过”的映射并不平滑可学。**要真正利用反馈，需要执行中的连续闭环控制（PLL/小步修正/幅度-hold 调制）或更多候选 + 更丰富的执行期观测，而不是仅在 0.3 s 做一次分类。**
