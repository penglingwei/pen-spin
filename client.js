/**
 * Client half of `pen-spin` — the right-sidebar "转笔" page.
 *
 * Renders a React page directly in the `sidebar.right.pane.tab` seat (no
 * iframe): a 3-policy × 128-drop summary, a 3D Canvas replay of any recorded
 * drop (pen + 23-body hand skeleton from the real MuJoCo simulation), a seed
 * grid, and a rule-compliance audit of the 365-byte open-loop policy.
 *
 * Data comes from the Host half over `/pen-spin/state`, `/pen-spin/trajectory`
 * (no viewer route, no session data, no model calls).
 */
window.__ModuleLoader__.load({
  id: 'pen-spin',
  factory: function (require) {
    const React = require('react')
    const h = React.createElement
    const { useState, useEffect, useRef, useCallback, useMemo } = React

    const NS = 'penSpinView'
    const TAB_ID = 'pen-spin'
    const TAB_KIND = 'pen-spin'
    const API_PATH = '/pen-spin'

    /* ------------------------------------------------------------------ *
     * Locale
     * ------------------------------------------------------------------ */

    const zh = {
      tabTitle: '转笔',
      tabGuideDesc: '365 字节脚本转笔 · 3 组配置 × 128 个种子、3D 回放与合规审查',
      panelAria: '脚本转笔评测与回放面板',
      title: '脚本转笔',
      subtitle: '3 种笔型 × 6 种手型（原版 + 5 只随机手）· 每组 128 次落笔 · MuJoCo CPU 回放',
      badgeCpu: '仅 CPU',
      badgeBytes: '365 B 策略',
      loading: '正在读取评测数据…',
      loadError: '评测数据读取失败',
      noSummary: '尚无评测数据。请先运行 runtime/simulate.py summary 生成 data/summary.json。',
      retry: '重试',
      policyHeading: '策略与结果',
      passCount: '{passed}/{total}',
      passRate: '{rate}%',
      statPass: '通过率',
      statPassSub: '{passed}/{total} 次',
      statTurns: '通过时平均圈数',
      statTurnsSub: '全部平均 {mean}',
      statFail: '失败',
      statFailSub: '落地 {hit} 次',
      replayHeading: '3D 回放',
      replayHint: '拖动旋转 · ⌘/Ctrl+滚轮或捏合缩放 · 双击复位',
      replayLoading: '正在仿真这次落笔（通常 1–3 秒）…',
      replayError: '回放加载失败',
      play: '播放',
      pause: '暂停',
      replay: '重播',
      speedLabel: '速度',
      view3d: '3D',
      viewTop: '俯视',
      viewSide: '侧视',
      viewReset: '复位视角',
      timeLabel: '{t} / {end} s',
      seedTag: '种子 {seed}',
      pass: 'PASS',
      fail: 'FAIL',
      turnsNow: '有效圈数',
      turnsFinal: '最终 {turns}',
      touchedLabel: '触笔',
      touchedAt: '触笔于 {t} s',
      touchedNever: '未触笔',
      hitLabel: '落地',
      hitAt: '落地于 {t} s',
      noHit: '全程未落地',
      poseLabel: '手势',
      poseValue: '起始 #{start} → 当前 #{now}',
      poseNote: '8 个手势（#1–#8）循环，每 120 ms 换一个；起始手势只由首次相机读数的高度与朝向决定。',
      failNoteHit: '第 {t} s 笔碰地，回放停在落地后 0.4 s；有效圈数自落地起冻结（与 eval.py 一致）。',
      failNoteUntouched: '60 s 内手始终没有碰到笔。',
      failNoteWarning: '求解器告警，按规则计为失败。',
      gridHeading: '128 次落笔',
      gridHint: '点击色块回放。',
      playFromFirst: '从头播放',
      playFromFirstTitle: '从第一个种子开始播放',
      endTitle: '播放结束',
      prevSeed: '上一个',
      nextSeed: '下一个',
      autoSync: '自动同步已开启：数据或界面更新后自动刷新',
      autoRefreshedAt: '自动同步：数据已于 {at} 刷新',
      matrixHeading: '笔型 × 手型',
      matrixCorner: '笔型',
      handBaseline: '基准',
      detailsHeading: '数据与审查',
      detailsSub: '按需查看',
      matrixSub: '128 次落笔通过率',
      matrixHint: '点格子 → 从第一个种子开始播放；绿 = 高通过，橙 = 少量通过，灰 = 0/128。',
      matrixCurrent: '当前：',
      matrixPick: '点击从第一个种子开始播放',
      matrixAria: '笔型 {pen} × 手型 {hand}：{passed}/{total} 通过，{rate}',
      filterAll: '全部',
      filterPass: '通过',
      filterFail: '失败',
      gridCellAria: '种子 {seed}，{result}，{turns} 圈',
      canvasAria: '3D 回放：种子 {seed}，{result}，{turns} 圈；笔与 23 节机械手骨架',
      scrubLabel: '播放进度',
      filterLabel: '筛选',
      zoomIn: '放大',
      zoomOut: '缩小',
      auditChip: '规则审查：不算作弊',
      auditJump: '看依据',
      auditCurrent: '当前策略 {passed}/{total} 通过，失败中落地 {hit} 次',
      poseCount: '{poses} 个手势 / {joints} 关节',
      failListHeading: '失败的落笔（{n}）',
      failListEmpty: '这一组全部通过。',
      failRow: '{seed}',
      failRowMeta: '{turns} 圈 · {hit}',
      failChipAria: '种子 {seed}，{turns} 圈，{hit}',
      landedAt: '{t} s 落地',
      noLanding: '未落地',
      auditHeading: '规则与合规审查',
      auditVerdict: '结论：不算作弊（按任务规则与交付物审查）',
      auditIntro: '365b.py 是一个纯开环查表策略：8 个手势 × 22 个关节角，共 176 个常量；只在落笔瞬间读取一次带噪相机数据，之后不再观测仿真，也不调用仿真器。',
      auditNoteHeading: '保留意见与边界',
      auditItems: [
        {
          ok: 'ok',
          title: '只用一次相机读数',
          detail: 'play(eye) 只读取 e[2]（笔心高度）与 e[3]、e[4]（笔轴水平朝向分量），不读位置 x/y，也没有任何后续观测。任务允许的输入正是“释放瞬间的一次带噪相机读数，6 个 float32”。',
        },
        {
          ok: 'ok',
          title: '开环，没有运行期作弊通道',
          detail: '策略是单个 lambda：无 import、无文件/网络/时钟/随机数，函数体只对 e 做算术并查表。运行时它拿不到 MjModel/MjData，不能改物理、读种子或碰评测变量。',
        },
        {
          ok: 'ok',
          title: '无神经网络、梯度下降、外部数据或示范',
          detail: '策略本体只有 176 个角度常量（8×22），全部内联在 365 字节里；没有权重文件、演示数据或外部奖励。仓库描述的开发方式是“在仿真里自评圈数并迭代”，属于任务允许的自仿真交互；Unitree 的参考示范只用于对照组网络（6.9%），本策略没有用。',
        },
        {
          ok: 'ok',
          title: '不针对具体种子',
          detail: '起始手势仅由 eye 决定。128 次独立落笔与论文 1,024 次 GPU 评测在抽样误差内一致：原版 86.7% vs 89.2%，粗笔原版 88.3% vs 84.9%，粗笔调整版 92.2% vs 90.1%。365 字节也存不下 1,024 个种子的答案。',
        },
        {
          ok: 'ok',
          title: '计分口径没有被钻空子',
          detail: '按任务定义，有效圈数 = 每 5 ms 笔轴单位向量叉积 z 分量累加后取绝对值 ÷ 2π，落地即冻结并判失败。这条策略让笔绕竖直轴做水平旋转（通过样本约 30.7 圈 / 60 s，失败样本通常不足 1 圈）；反转会抵消、笔竖起来转几乎不计，它没有利用这些少计分情形，也没有落地后继续刷圈。',
        },
        {
          ok: 'note',
          title: '唯一保留：仓库 CPU 评测的隔离性',
          detail: 'unitree/eval.py 用 run_path 在同一进程里执行策略文件，理论上恶意脚本可以通过栈帧或替换模块篡改评测；365b.py 完全没有这样做。官方独立评测按 TASK.md 是“另一进程评分”，并使用 GPU MuJoCo Warp 3.15.0、批量 1,024。另：手腕固定、物理无随机化是任务设定，不是漏洞。',
        },
      ],
      auditSources: '规则依据：prompts/unitree/TASK.md（输入仅一次 6 维读数、禁止网络/梯度/外部数据、专用数据计入字节数、独立评测另进程评分）。',
      scriptHeading: '365 字节脚本全文',
      scriptMeta: '{bytes} B · 无 import · 无文件/网络/随机数/时钟',
      scriptNote: '每个字符 c 解出一个关节角：((ord(c)+26) % 226 − 127) × 0.014 rad；176 个字符 = 8 个手势 × 22 个关节。',
      physicsHeading: '物理引擎与场景设定',
      physicsMeta: 'MuJoCo 3.15.0 · CPU · 100 次求解迭代',
      physicsRows: [
        ['引擎', 'MuJoCo 3.15.0（CPU）：implicitfast 积分、Newton 求解器 100 次迭代、椭圆摩擦锥、impratio 10；重力 9.81 m/s²；无学习/神经网络物理。'],
        ['手', 'Unitree Dex5-S 右手：固定右手掌（手腕不动）+ 5 指；22 个铰链关节（食指 4、中指 4、无名指 4、小指 5、拇指 5），关节限位来自模型；整手约 0.566 kg；47 个凸网格碰撞体（摩擦 0.3/0.8，condim=6，含扭转/滚动）。'],
        ['驱动', '44 个执行器：偶数编号 22 个位置伺服（力 = kp·(目标角 − 当前角)，kp 1.0–2.71）；奇数编号 22 个速度阻尼（目标 0，力 = −k·qvel，k 0.078–0.133）。策略每 20 ms 下发 22 个绝对目标角。'],
        ['时间', '物理步长 5 ms（200 Hz）；控制 50 Hz（每 4 个物理步更新一次目标）；一次落笔 60 s = 12,000 个物理步 = 3,000 个控制 tick。'],
        ['关节摩擦', '每个物理步对 22 个手关节设 frictionloss = 动摩擦 + (静摩擦 − 动摩擦)·exp(−(qvel/speed)²)；静摩擦 0.064–0.255、动摩擦 0.029–0.125、speed = 0.05；关节阻尼 0.0015–0.012，armature 6.1e-5–1.8e-3。'],
        ['笔', '230 mm × 16 mm 圆柱（胶囊：半径 8 mm、半长 115 mm），质量 35 g，自由刚体（6 自由度），从静止释放；粗笔版半径 8.8 mm（直径 17.6 mm），质量仍 35 g；笔接触 condim=3、solref 0.01/1.5。'],
        ['地面', 'z = 0 平面，摩擦 0.5；手腕固定；无额外推力，物理参数不做随机化（任务设定）。'],
        ['落笔初值', '笔心独立均匀：x ∈ [−0.115, −0.085] m、y ∈ [−0.015, 0.015] m、z ∈ [0.35, 0.65] m；偏航 ±180°、俯仰 ±10°、滚转 0；手 22 关节从零位静止开始。'],
        ['观测', '只在释放瞬间给一次带噪相机读数（6 个 float32）：掌坐标系下笔心位置（0.25·tanh(4p)，逐轴 ±8 mm 偏移 + ±2 mm 噪声）与笔轴单位方向（绕两随机轴旋转 ±0.05 / ±0.015 rad）。'],
        ['判定', '手碰到笔 + 60 s 内笔不触地 + 有效净圈 ≥ 10；有效圈数 = 每 5 ms 笔轴叉积 z 分量累加取绝对值 ÷ 2π，首次触地起冻结；求解器告警判失败。'],
        ['两套评测', '本插件复现仓库 CPU 评测（CPU MuJoCo 3.15.0，128 个种子）；论文视频的 1,024 次独立落笔按 TASK.md 用 GPU MuJoCo Warp 3.15.0（批量 1,024，100 次迭代）。'],
      ],
      rerunHeading: '结果来源与复现',
      rerunBody: '本页 3×128 次落笔由 runtime/simulate.py 在本机重跑：落笔分布、摩擦模型、50 Hz 控制、5 ms 物理步长和判定规则与 unitree/eval.py 相同；通过/失败逐 seed 与仓库 eval.py 输出一致（圈数误差 < 0.01）。',
      robustHeading: '随机手指长度鲁棒性',
      robustScheme: '方案：{hands} 只随机手 × {seeds} 个种子（{start}–{end}）；22 段手指连杆独立缩放：掌→指根 {base}、指节 {phalanx}（人手常见范围）；手掌、关节轴/限位、网格与质量不变，策略与种子不变。',
      robustBaseline: '原版手',
      robustRandom: '随机手',
      robustVerdictZero: '结论：随机手长后，{policy}的成功率从 {baseline} 降到 0（{passed}/{total}）——这个开环 8 手势查表对指长极其敏感，只适配标称手型。',
      robustVerdictSome: '结论：随机手长后，{policy}的成功率从 {baseline} 降到 {rate}（{passed}/{total}）——这个开环 8 手势查表对指长很敏感。',
      robustSweepHeading: '随机幅度扫描（16 mm 原版笔；±2%–±10% 每档 3 只手 × 32 种子，±15% 为 6 只手 × 128 种子）',
      robustSweepRow: '指节 ±{a}%',
      robustSweepMeta: '{passed}/{total} · {rate}',
      robustPickHint: '点随机手 → 回放该手最佳种子；也可在回放区「手型」切换。',
      handLabel: '手型',
      handNominal: '原版手',
      handRandomShort: '随机手',
      handNominalTitle: '标称手型：原始 Unitree Dex5-S 手指长度',
      handOptionTitle: '随机手 #{n} · 该手 {passed}/{total} 通过 · hand seed {seed}',
      handNote: '当前回放：{hand} · 该手 {passed}/{total} 通过 · 手指缩放 ×{lo}–{hi}；128 格与失败列表为原版手数据。',
      handUnknownNote: '当前手型不在随机手列表中，回放将按原版手处理。',
      backToNominal: '切回原版手',
      replayHelpSummary: '手势、判定与操作说明',
      replayIdle: '回放会在滚动到此处时按需加载。',
      tabResults: '128 落笔',
      tabRobust: '随机手长',
      tabAudit: '规则审查',
      tabResultsAria: '128 次落笔结果',
      tabRobustAria: '随机手指长度鲁棒性',
      tabAuditAria: '规则与合规审查',
      robustSweepSummary: '随机幅度扫描（±2%–±15%）',
      rerunEngine: '引擎：MuJoCo {mujoco} · NumPy {numpy} · Python {python}',
      generatedAt: '数据生成于 {at}',
      footerSource: '仿真与策略来自 Trinkle23897/beating-neural-nets（unitree/），仅用于本机回放与审查。',
      seedRange: '种子 {from}–{to}',
      viewLabel: '视角',
      selected: '选中',
      clearanceLabel: '笔底离地',
      clearanceValue: '{v} m',
      clearanceNote: '离地余量 ≤ 0 即判定落地',
    }

    const en = {
      tabTitle: 'Pen spin',
      tabGuideDesc: '365-byte scripted pen spinning · 3 configurations × 128 seeds, 3D replay and compliance audit',
      panelAria: 'Scripted pen-spinning evaluation and replay panel',
      title: 'Scripted pen spin',
      subtitle: '3 pen setups × 6 hands (nominal + 5 random) · 128 drops each · MuJoCo CPU replay',
      badgeCpu: 'CPU only',
      badgeBytes: '365 B policy',
      loading: 'Loading evaluation data…',
      loadError: 'Failed to load evaluation data',
      noSummary: 'No evaluation data yet. Run runtime/simulate.py summary to produce data/summary.json.',
      retry: 'Retry',
      policyHeading: 'Policy and results',
      passCount: '{passed}/{total}',
      passRate: '{rate}%',
      statPass: 'Pass rate',
      statPassSub: '{passed}/{total} drops',
      statTurns: 'Mean turns when passing',
      statTurnsSub: 'All drops: {mean}',
      statFail: 'Failures',
      statFailSub: 'Floor hits: {hit}',
      replayHeading: '3D replay',
      replayHint: 'Drag to orbit · ⌘/Ctrl+wheel or pinch to zoom · double-click to reset',
      replayLoading: 'Simulating this drop (usually 1–3 s)…',
      replayError: 'Replay failed to load',
      play: 'Play',
      pause: 'Pause',
      replay: 'Replay',
      speedLabel: 'Speed',
      view3d: '3D',
      viewTop: 'Top',
      viewSide: 'Side',
      viewReset: 'Reset view',
      timeLabel: '{t} / {end} s',
      seedTag: 'Seed {seed}',
      pass: 'PASS',
      fail: 'FAIL',
      turnsNow: 'Effective turns',
      turnsFinal: 'final {turns}',
      touchedLabel: 'Touch',
      touchedAt: 'touched at {t} s',
      touchedNever: 'never touched',
      hitLabel: 'Floor',
      hitAt: 'hit floor at {t} s',
      noHit: 'never touched the floor',
      poseLabel: 'Pose',
      poseValue: 'start #{start} → now #{now}',
      poseNote: '8 poses (#1–#8) cycle every 120 ms; the start pose is picked from the first camera reading only (height + orientation).',
      failNoteHit: 'The pen hit the floor at {t} s; the replay stops 0.4 s later and turns freeze at the hit (same as eval.py).',
      failNoteUntouched: 'The hand never touched the pen within 60 s.',
      failNoteWarning: 'Solver warning; counted as a failure by the rules.',
      gridHeading: '128 drops',
      gridHint: 'Click a cell to replay.',
      playFromFirst: 'Play from first',
      playFromFirstTitle: 'Play the group from the first seed',
      endTitle: 'Playback ended',
      prevSeed: 'Previous',
      nextSeed: 'Next',
      autoSync: 'Auto-sync on: data and UI refresh automatically',
      autoRefreshedAt: 'Auto-sync: data refreshed at {at}',
      matrixHeading: 'Pen × hand',
      matrixCorner: 'Pen',
      handBaseline: 'baseline',
      detailsHeading: 'Data and audit',
      detailsSub: 'On demand',
      matrixSub: 'Pass rate over 128 drops',
      matrixHint: 'Click a cell → play that pen × hand group from the first seed; green = high, amber = few passes, grey = 0/128.',
      matrixCurrent: 'Now: ',
      matrixPick: 'Click to play this group from the first seed',
      matrixAria: 'Pen {pen} × hand {hand}: {passed}/{total} passing, {rate}',
      filterAll: 'All',
      filterPass: 'Pass',
      filterFail: 'Fail',
      gridCellAria: 'Seed {seed}, {result}, {turns} turns',
      canvasAria: '3D replay: seed {seed}, {result}, {turns} turns; pen and 23-body hand skeleton',
      scrubLabel: 'Playback position',
      filterLabel: 'Filter',
      zoomIn: 'Zoom in',
      zoomOut: 'Zoom out',
      auditChip: 'Audit: not cheating',
      auditJump: 'See evidence',
      auditCurrent: 'Current policy: {passed}/{total} passing, {hit} of the failures hit the floor',
      poseCount: '{poses} poses / {joints} joints',
      failListHeading: 'Failed drops ({n})',
      failListEmpty: 'Every drop passed for this configuration.',
      failRow: '{seed}',
      failRowMeta: '{turns} turns · {hit}',
      failChipAria: 'Seed {seed}, {turns} turns, {hit}',
      landedAt: 'floor at {t} s',
      noLanding: 'no floor hit',
      auditHeading: 'Rules and compliance audit',
      auditVerdict: 'Verdict: not cheating (audited against the task rules and the delivered artifact)',
      auditIntro: '365b.py is a pure open-loop lookup: 8 hand poses × 22 joint angles = 176 constants. It reads the single noisy camera snapshot at release, then never observes or calls the simulator again.',
      auditNoteHeading: 'Caveats and boundaries',
      auditItems: [
        {
          ok: 'ok',
          title: 'One camera reading only',
          detail: 'play(eye) reads only e[2] (pen height) and e[3], e[4] (horizontal direction of the pen axis); it ignores x/y and receives no later observation. The task input is exactly “one noisy camera reading at release, 6 float32”.',
        },
        {
          ok: 'ok',
          title: 'Open loop, no runtime cheat channel',
          detail: 'The policy is one lambda: no imports, no file/network/clock/randomness; the body only does arithmetic on e and a table lookup. At run time it has no MjModel/MjData, cannot change physics, read seeds, or touch evaluator variables.',
        },
        {
          ok: 'ok',
          title: 'No neural net, gradients, external data or demos',
          detail: 'The policy is 176 angle constants (8×22) inlined in 365 bytes: no weights, demonstrations or external reward. The repo describes an allowed loop of self-scored simulation iterations; the Unitree reference demo was used only by the neural baseline (6.9%), not here.',
        },
        {
          ok: 'ok',
          title: 'Not tuned to specific seeds',
          detail: 'The start pose depends only on eye. The 128 drops here agree with the 1,024-drop GPU evaluation within sampling noise: original 86.7% vs 89.2%, thick-original 88.3% vs 84.9%, thick-adjusted 92.2% vs 90.1%. 365 bytes cannot store answers for 1,024 seeds.',
        },
        {
          ok: 'ok',
          title: 'The metric is not gamed',
          detail: 'By definition, effective turns = |Σ cross(u_t, u_{t+1}).z| / 2π every 5 ms, frozen at floor contact, and a floor hit fails. This policy rotates the pen horizontally about the vertical axis (about 30.7 turns in 60 s when passing; failing drops usually stay below 1 turn); reversals cancel and vertical spinning barely counts, so it does not rely on those loopholes, nor does it keep scoring after hitting the floor.',
        },
        {
          ok: 'note',
          title: 'Only caveat: isolation of the repo CPU harness',
          detail: 'unitree/eval.py runs the policy file in-process via run_path, so a hostile script could in principle tamper with the evaluator through stack frames or module substitution; 365b.py does nothing of the sort. The official independent evaluation scores in a separate process with GPU MuJoCo Warp 3.15.0 at batch 1,024 (TASK.md). Fixed wrist and no physics randomization are task settings, not loopholes.',
        },
      ],
      auditSources: 'Rules: prompts/unitree/TASK.md (one 6-float reading, no networks/gradients/external data, all dedicated data counted in bytes, separate-process evaluation).',
      scriptHeading: 'The 365-byte script',
      scriptMeta: '{bytes} B · no imports · no files/network/randomness/clock',
      scriptNote: 'Each char c decodes one joint angle: ((ord(c)+26) % 226 − 127) × 0.014 rad; 176 chars = 8 poses × 22 joints.',
      physicsHeading: 'Physics engine and scene',
      physicsMeta: 'MuJoCo 3.15.0 · CPU · 100 solver iterations',
      physicsRows: [
        ['Engine', 'MuJoCo 3.15.0 (CPU): implicitfast integrator, Newton solver at 100 iterations, elliptic friction cone, impratio 10; gravity 9.81 m/s²; no learned/neural physics.'],
        ['Hand', 'Unitree Dex5-S right hand: fixed right palm (wrist does not move) + 5 fingers; 22 hinge joints (index 4, middle 4, ring 4, little 5, thumb 5) with model joint limits; hand mass ≈ 0.566 kg; 47 convex-mesh collision geoms (friction 0.3/0.8, condim=6 with torsional/rolling friction).'],
        ['Actuation', '44 actuators: 22 even-indexed position servos (force = kp·(target − qpos), kp 1.0–2.71) and 22 odd-indexed velocity dampers (target 0, force = −k·qvel, k 0.078–0.133). The policy sends 22 absolute joint targets every 20 ms.'],
        ['Timing', 'Physics step 5 ms (200 Hz); control 50 Hz (targets updated every 4 physics steps); one 60 s drop = 12,000 physics steps = 3,000 control ticks.'],
        ['Joint friction', 'Every physics step sets frictionloss = kinetic + (static − kinetic)·exp(−(qvel/speed)²) on the 22 hand joints; static 0.064–0.255, kinetic 0.029–0.125, speed 0.05; joint damping 0.0015–0.012, armature 6.1e-5–1.8e-3.'],
        ['Pen', '230 mm × 16 mm cylinder (capsule: radius 8 mm, half-length 115 mm), mass 35 g, free rigid body (6 DOF) released from rest; thick variant radius 8.8 mm (diameter 17.6 mm), still 35 g; pen contact condim=3, solref 0.01/1.5.'],
        ['Floor', 'z = 0 plane, friction 0.5; wrist fixed; no extra forces and no physics randomization (task setting).'],
        ['Drop starts', 'Pen centre independent uniform: x ∈ [−0.115, −0.085] m, y ∈ [−0.015, 0.015] m, z ∈ [0.35, 0.65] m; yaw ±180°, pitch ±10°, roll 0; the 22 hand joints start at zero, at rest.'],
        ['Observation', 'One noisy camera reading at release (6 float32): pen centre in the palm frame (0.25·tanh(4p), per-axis ±8 mm shift + ±2 mm noise) and the unit pen axis (rotated around two random axes by ±0.05 / ±0.015 rad).'],
        ['Pass rule', 'Hand touches the pen + no floor contact within 60 s + ≥ 10 effective net turns; effective turns = |Σ pen-axis cross-product z every 5 ms| ÷ 2π, frozen at the first floor contact; solver warnings fail.'],
        ['Two evaluations', 'This plugin reproduces the repo CPU evaluation (CPU MuJoCo 3.15.0, 128 seeds); the 1,024 independent drops in the video used GPU MuJoCo Warp 3.15.0 per TASK.md (batch 1,024, 100 iterations).'],
      ],
      rerunHeading: 'Provenance and reproduction',
      rerunBody: 'The 3×128 drops on this page were re-run locally by runtime/simulate.py with the same drop distribution, friction model, 50 Hz control, 5 ms physics step and pass rule as unitree/eval.py; pass/fail matches the repo evaluator seed by seed (turn values within 0.01).',
      robustHeading: 'Random finger-length robustness',
      robustScheme: 'Setup: {hands} random hands × {seeds} seeds ({start}–{end}); 22 finger links scaled independently — palm→knuckle {base}, phalanx {phalanx} (typical human range); palm, joint axes/limits, meshes and masses unchanged, policy and seeds unchanged.',
      robustBaseline: 'Nominal hand',
      robustRandom: 'Random hands',
      robustVerdictZero: 'Verdict: with random finger lengths, {policy} drops from {baseline} to 0 ({passed}/{total}) — this open-loop 8-pose lookup is extremely sensitive to finger geometry and only fits the nominal hand.',
      robustVerdictSome: 'Verdict: with random finger lengths, {policy} drops from {baseline} to {rate} ({passed}/{total}) — this open-loop 8-pose lookup is very sensitive to finger geometry.',
      robustSweepHeading: 'Amplitude sweep (16 mm original pen; ±2%–±10%: 3 hands × 32 seeds each, ±15%: 6 hands × 128 seeds)',
      robustSweepRow: 'phalanx ±{a}%',
      robustSweepMeta: '{passed}/{total} · {rate}',
      robustPickHint: 'Click a random hand → replay its best seed; or switch hands in the replay "Hand" selector.',
      handLabel: 'Hand',
      handNominal: 'Nominal',
      handRandomShort: 'Random hand',
      handNominalTitle: 'Nominal hand: original Unitree Dex5-S finger lengths',
      handOptionTitle: 'Random hand #{n} · {passed}/{total} passing · hand seed {seed}',
      handNote: 'Replaying: {hand} · {passed}/{total} passing · finger links ×{lo}–{hi}; the 128 grid and failure list are nominal-hand data.',
      handUnknownNote: 'This hand is not in the random-hand list; the replay falls back to the nominal hand.',
      backToNominal: 'Back to nominal',
      replayHelpSummary: 'Poses, pass rule and controls',
      replayIdle: 'The replay loads on demand when scrolled into view.',
      tabResults: '128 drops',
      tabRobust: 'Random hands',
      tabAudit: 'Audit',
      tabResultsAria: '128 drop results',
      tabRobustAria: 'Random finger-length robustness',
      tabAuditAria: 'Rules and compliance audit',
      robustSweepSummary: 'Amplitude sweep (±2%–±15%)',
      rerunEngine: 'Engine: MuJoCo {mujoco} · NumPy {numpy} · Python {python}',
      generatedAt: 'Data generated at {at}',
      footerSource: 'Simulation and policies from Trinkle23897/beating-neural-nets (unitree/), for local replay and review.',
      seedRange: 'Seeds {from}–{to}',
      viewLabel: 'View',
      selected: 'Selected',
      clearanceLabel: 'Pen clearance',
      clearanceValue: '{v} m',
      clearanceNote: 'clearance ≤ 0 counts as a floor hit',
    }

    function currentLocale(props) {
      const explicit = props && (props.locale === 'en' || props.locale === 'zh') ? props.locale : ''
      if (explicit !== '') return explicit
      return uiIsEnglish() ? 'en' : 'zh'
    }

    function makeT(props) {
      const t = props !== null && props !== undefined && typeof props.t === 'function' ? props.t : null
      const locale = currentLocale(props)
      return function (key, fallback) {
        if (t !== null) {
          try {
            const value = t(key, fallback)
            if (value !== undefined && value !== null && String(value) !== '') return String(value)
          } catch { /* fall back below */ }
        }
        const table = locale === 'en' ? en : zh
        return table[key] !== undefined ? table[key] : fallback
      }
    }

    function fmt(template, values) {
      return String(template || '').replace(/\{(\w+)\}/g, (match, key) => {
        const v = values && values[key]
        return v === undefined || v === null ? match : String(v)
      })
    }

    function pickLabel(value, locale) {
      if (value !== null && typeof value === 'object') {
        return (locale === 'en' ? value.en : value.zh) || value.zh || value.en || ''
      }
      return value === undefined || value === null ? '' : String(value)
    }

    /* ------------------------------------------------------------------ *
     * Host API access
     * ------------------------------------------------------------------ */

    function remotePrefix() {
      try {
        const host = String(window.location.hostname || '')
        const local = host === '' || host === 'localhost' || host === '127.0.0.1' || host === '::1' || host === '[::1]'
        return local ? '' : '/remote'
      } catch {
        return ''
      }
    }

    /* ------------------------------------------------------------------ *
     * Auto-refresh helpers: version payload parsing + DSH module access
     * ------------------------------------------------------------------ */

    let activeClientCtx = null

    function clientModulesService() {
      try {
        if (!activeClientCtx) return null
        if (activeClientCtx.modules) return activeClientCtx.modules
        if (typeof activeClientCtx.get === 'function') return activeClientCtx.get('modules') || null
      } catch { /* ignore */ }
      return null
    }

    function versionOf(body) {
      const src = body && typeof body === 'object' ? body : {}
      return {
        dataRev: String(src.dataRev || ''),
        uiRev: String(src.uiRev || ''),
        uiReloadable: src.uiReloadable === true,
        hostRev: String(src.hostRev || ''),
        simRev: String(src.simRev || ''),
      }
    }

    /* Selection survives the UI/HMR remount (and page reloads). */
    const SELECTION_KEY = 'pen-spin:selection:v1'

    function readStoredSelection() {
      try {
        if (typeof localStorage === 'undefined') return null
        const raw = localStorage.getItem(SELECTION_KEY)
        if (!raw) return null
        const parsed = JSON.parse(raw)
        if (!parsed || typeof parsed !== 'object') return null
        const out = {}
        if (typeof parsed.policyId === 'string' && parsed.policyId) out.policyId = parsed.policyId
        if (typeof parsed.hand === 'string' && parsed.hand) out.hand = parsed.hand
        if (Number.isInteger(parsed.seed)) out.seed = parsed.seed
        return out
      } catch { return null }
    }

    function storeSelection(sel) {
      try {
        if (typeof localStorage !== 'undefined') localStorage.setItem(SELECTION_KEY, JSON.stringify(sel))
      } catch { /* storage is best-effort */ }
    }

    function apiCandidates(path) {
      const prefix = remotePrefix()
      const direct = API_PATH + path
      return prefix === '' ? [direct] : [direct, prefix + direct]
    }

    async function apiJson(path, init) {
      const urls = apiCandidates(path)
      let lastError = null
      for (let i = 0; i < urls.length; i++) {
        const url = urls[i]
        try {
          const response = await fetch(url, Object.assign({ credentials: 'same-origin', cache: 'no-store' }, init || {}))
          let body = null
          try { body = await response.json() } catch { body = null }
          if (response.ok && body && body.ok !== false) return body
          const code = body && body.error && body.error.code ? body.error.code : ''
          const message = body && body.error
            ? (typeof body.error === 'string' ? body.error : (body.error.message || code || ('HTTP ' + response.status)))
            : ('HTTP ' + response.status)
          lastError = new Error(message)
          lastError.code = code
          if (code === 'not-found' || response.status === 404 || response.status === 401 || response.status === 403) continue
          throw lastError
        } catch (error) {
          lastError = error
          if (i + 1 >= urls.length) throw error
        }
      }
      throw lastError || new Error('request failed')
    }

    /* ------------------------------------------------------------------ *
     * Trajectory decoding and math
     * ------------------------------------------------------------------ */

    function base64ToFloat32(base64) {
      const binary = atob(base64)
      const bytes = new Uint8Array(binary.length)
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)
      return new Float32Array(bytes.buffer)
    }

    function decodeTrajectory(data) {
      const flat = base64ToFloat32(data.framesBase64)
      return Object.assign({}, data, {
        flat,
        stride: data.frameStrideFloats,
        handBodies: data.handBodyCount,
        fps: data.frameDt > 0 ? 1 / data.frameDt : 25,
        _sample: null,
        _axis: [0, 0, 0],
      })
    }

    function makeSample(traj) {
      return {
        bodies: new Float32Array(traj.handBodies * 3),
        pen: new Float32Array(3),
        quat: new Float32Array(4),
      }
    }

    function sampleTrajectory(traj, time, out) {
      const last = traj.frameCount - 1
      const f = Math.max(0, Math.min(last, time / traj.frameDt))
      const i0 = Math.floor(f)
      const i1 = Math.min(last, i0 + 1)
      const a = f - i0
      const { flat, stride, handBodies } = traj
      const o0 = i0 * stride
      const o1 = i1 * stride
      const nb = handBodies * 3
      for (let k = 0; k < nb; k++) out.bodies[k] = flat[o0 + k] * (1 - a) + flat[o1 + k] * a
      for (let k = 0; k < 3; k++) out.pen[k] = flat[o0 + nb + k] * (1 - a) + flat[o1 + nb + k] * a
      let w0 = flat[o0 + nb + 3], x0 = flat[o0 + nb + 4], y0 = flat[o0 + nb + 5], z0 = flat[o0 + nb + 6]
      let w1 = flat[o1 + nb + 3], x1 = flat[o1 + nb + 4], y1 = flat[o1 + nb + 5], z1 = flat[o1 + nb + 6]
      if (w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1 < 0) { w1 = -w1; x1 = -x1; y1 = -y1; z1 = -z1 }
      let w = w0 + (w1 - w0) * a, x = x0 + (x1 - x0) * a, y = y0 + (y1 - y0) * a, z = z0 + (z1 - z0) * a
      const n = Math.hypot(w, x, y, z) || 1
      out.quat[0] = w / n; out.quat[1] = x / n; out.quat[2] = y / n; out.quat[3] = z / n
      return out
    }

    function axisFromQuat(quat, out) {
      const w = quat[0], x = quat[1], y = quat[2], z = quat[3]
      out[0] = 1 - 2 * (y * y + z * z)
      out[1] = 2 * (x * y + w * z)
      out[2] = 2 * (x * z - w * y)
      return out
    }

    const HIT_TAIL_SECONDS = 0.4

    /* Playlist order inside one pen x hand group: first seed and the next one. */
    function firstSeedIn(results) {
      return Array.isArray(results) && results.length ? results[0].seed : null
    }

    function nextSeedIn(results, seed) {
      if (!Array.isArray(results) || !results.length) return null
      const index = results.findIndex((row) => row && row.seed === seed)
      if (index < 0 || index >= results.length - 1) return null
      return results[index + 1].seed
    }

    function prevSeedIn(results, seed) {
      if (!Array.isArray(results) || !results.length) return null
      const index = results.findIndex((row) => row && row.seed === seed)
      if (index <= 0) return null
      return results[index - 1].seed
    }

    function playEndOf(traj) {
      if (!traj) return 0
      const full = 60
      if (traj.warning) return Math.max(0.05, Math.min(full, traj.endTime || full))
      if (traj.hitTime !== null && traj.hitTime !== undefined) return Math.min(full, Math.max(0.2, traj.hitTime + HIT_TAIL_SECONDS))
      return full
    }

    /**
     * Where a replay should start: 0 for passes and short fails; for a late
     * floor hit (e.g. 56.9 s) jump to just before the landing so the user sees
     * the failure instead of waiting through a minute of spinning.
     */
    function clipStartOf(traj) {
      if (!traj) return 0
      if (traj.hitTime !== null && traj.hitTime !== undefined && traj.hitTime > 2.5) {
        return Math.max(0, traj.hitTime - 1.6)
      }
      return 0
    }

    /** Local "YYYY-MM-DD HH:mm" for the summary's ISO-like generatedAt stamp. */
    function formatStamp(value) {
      if (!value) return ''
      const text = String(value)
      try {
        const normalized = text.replace(/([+-]\d{2})(\d{2})$/, '$1:$2')
        const d = new Date(normalized)
        if (Number.isNaN(d.getTime())) return text
        const pad = (n) => String(n).padStart(2, '0')
        return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()) + ' ' + pad(d.getHours()) + ':' + pad(d.getMinutes())
      } catch { return text }
    }

    function poseAt(traj, time) {
      if (!traj || typeof traj.startPose !== 'number') return 0
      const ticks = Math.max(0, Math.floor(time / 0.02))
      return (traj.startPose + Math.floor(ticks / 6)) % 8
    }

    function seriesAt(traj, key, time) {
      const arr = traj && traj[key]
      if (!Array.isArray(arr) || arr.length === 0) return 0
      const last = arr.length - 1
      const f = Math.max(0, Math.min(last, time / traj.frameDt))
      const i0 = Math.floor(f)
      const i1 = Math.min(last, i0 + 1)
      const a = f - i0
      return arr[i0] * (1 - a) + arr[i1] * a
    }

    /* ------------------------------------------------------------------ *
     * Theme detection for the Canvas artwork palette
     * ------------------------------------------------------------------ */

    const themeStore = { dark: false, subscribers: new Set(), observer: null, media: null, onChange: null }

    function detectDarkTheme() {
      try {
        if (typeof document !== 'undefined') {
          if (document.body && document.body.hasAttribute('data-ds-dark-theme')) return true
          const de = document.documentElement
          if (de) {
            const cs = String(de.style.colorScheme || '').toLowerCase()
            if (cs === 'dark') return true
            if (cs === 'light') return false
            const computed = getComputedStyle(de).colorScheme
            if (String(computed).toLowerCase() === 'dark') return true
            if (String(computed).toLowerCase() === 'light') return false
          }
        }
      } catch { /* fall through */ }
      try {
        return typeof window !== 'undefined' && typeof window.matchMedia === 'function' && window.matchMedia('(prefers-color-scheme: dark)').matches
      } catch {
        return false
      }
    }

    function refreshTheme() {
      const next = detectDarkTheme()
      if (next === themeStore.dark) return
      themeStore.dark = next
      themeStore.subscribers.forEach((listener) => { try { listener(next) } catch { /* ignore */ } })
    }

    function watchTheme() {
      if (themeStore.observer || themeStore.media) return
      try {
        if (typeof MutationObserver === 'function' && typeof document !== 'undefined') {
          const mo = new MutationObserver(refreshTheme)
          if (document.body) mo.observe(document.body, { attributes: true, attributeFilter: ['data-ds-dark-theme', 'style', 'class'] })
          mo.observe(document.documentElement, { attributes: true, attributeFilter: ['style', 'class', 'data-ds-dark-theme', 'data-ds-theme-source'] })
          themeStore.observer = mo
        }
      } catch { themeStore.observer = null }
      try {
        if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
          const mq = window.matchMedia('(prefers-color-scheme: dark)')
          themeStore.media = mq
          themeStore.onChange = () => refreshTheme()
          if (mq.addEventListener) mq.addEventListener('change', themeStore.onChange)
          else if (mq.addListener) mq.addListener(themeStore.onChange)
        }
      } catch { themeStore.media = null; themeStore.onChange = null }
    }

    function unwatchTheme() {
      try { if (themeStore.observer) themeStore.observer.disconnect() } catch { /* ignore */ }
      themeStore.observer = null
      try {
        if (themeStore.media && themeStore.onChange) {
          if (themeStore.media.removeEventListener) themeStore.media.removeEventListener('change', themeStore.onChange)
          else if (themeStore.media.removeListener) themeStore.media.removeListener(themeStore.onChange)
        }
      } catch { /* ignore */ }
      themeStore.media = null
      themeStore.onChange = null
    }

    function useDarkTheme() {
      const [dark, setDark] = useState(() => detectDarkTheme())
      useEffect(() => {
        themeStore.dark = detectDarkTheme()
        themeStore.subscribers.add(setDark)
        if (!themeStore.observer && !themeStore.media) watchTheme()
        try { setDark(themeStore.dark) } catch { /* ignore */ }
        return () => {
          themeStore.subscribers.delete(setDark)
          if (!themeStore.subscribers.size) unwatchTheme()
        }
      }, [])
      return dark
    }

    /* ------------------------------------------------------------------ *
     * 3D Canvas renderer (hand skeleton + capsule pen)
     * ------------------------------------------------------------------ */

    const FOV = (30 * Math.PI) / 180
    const VIEW_PRESETS = {
      three: { yaw: 0.56, pitch: 0.44, zoom: 1.0 },
      top: { yaw: 0.0, pitch: 1.45, zoom: 1.0 },
      side: { yaw: 0.0, pitch: 0.1, zoom: 1.0 },
    }

    const LIGHT_PALETTE = {
      floorFill: 'rgba(71,85,105,0.06)',
      grid: 'rgba(71,85,105,0.13)',
      gridStrong: 'rgba(71,85,105,0.26)',
      hand: '#e7b585',
      handEdge: '#a26c39',
      joint: '#f7d8b4',
      nail: '#fff2e2',
      pen: '#2f6fed',
      penEdge: '#1a3a91',
      penHi: '#b7ccff',
      penTip: '#ffffff',
      shadow: 'rgba(15,23,42,0.15)',
      contact: 'rgba(22,163,74,0.9)',
    }

    const DARK_PALETTE = {
      floorFill: 'rgba(148,163,184,0.07)',
      grid: 'rgba(148,163,184,0.16)',
      gridStrong: 'rgba(148,163,184,0.30)',
      hand: '#cf9967',
      handEdge: '#7c512c',
      joint: '#eac196',
      nail: '#f8e5cf',
      pen: '#7aa2ff',
      penEdge: '#1e3a8a',
      penHi: '#d3e0ff',
      penTip: '#ffffff',
      shadow: 'rgba(0,0,0,0.38)',
      contact: 'rgba(74,222,128,0.95)',
    }

    function makeCamera(cam, penZ, aspect, height, penX, penY, penBottomZ) {
      // Frame the hand normally; once the pen's lowest point drops below ~8.5 cm
      // (a floor hit and its short tail), zoom out a little and glide the target
      // part-way toward the pen so both the hand and the landing/roll stay on
      // screen instead of sliding off the canvas.  Passes keep the bottom above
      // ~8.5 cm, so their framing is unchanged.
      const lowest = Number.isFinite(penBottomZ) ? penBottomZ : penZ
      const low = Math.max(0, Math.min(1, (0.085 - lowest) / 0.07))
      const zLow = -0.045 - 0.11 * low
      const zHigh = Math.max(0.33, penZ + 0.11) + 0.11 * low
      const spanZ = zHigh - zLow
      const centerZ = (zHigh + zLow) / 2
      const px = Number.isFinite(penX) ? penX : 0
      const py = Number.isFinite(penY) ? penY : 0
      const target = [-0.072 + (px + 0.072) * low * 0.55, py * low * 0.55, centerZ]
      const distance = (spanZ / 2) / Math.tan(FOV / 2) / cam.zoom
      const cp = Math.cos(cam.pitch)
      const sp = Math.sin(cam.pitch)
      const cy = Math.cos(cam.yaw)
      const sy = Math.sin(cam.yaw)
      const dir = [cp * sy, -cp * cy, sp]
      const pos = [target[0] + dir[0] * distance, target[1] + dir[1] * distance, target[2] + dir[2] * distance]
      const f = [-dir[0], -dir[1], -dir[2]]
      let rx = f[1]
      let ry = -f[0]
      const rl = Math.hypot(rx, ry) || 1
      rx /= rl
      ry /= rl
      const right = [rx, ry, 0]
      const up = [ry * f[2], -rx * f[2], rx * f[1] - ry * f[0]]
      const focal = (height / 2) / Math.tan(FOV / 2)
      return { pos, f, right, up, focal, cx: 0, cy: 0, aspect }
    }

    function projectPoint(p, cam, width, height) {
      const vx = p[0] - cam.pos[0]
      const vy = p[1] - cam.pos[1]
      const vz = p[2] - cam.pos[2]
      const zc = vx * cam.f[0] + vy * cam.f[1] + vz * cam.f[2]
      if (zc <= 0.03) return null
      return {
        x: width / 2 + (cam.focal * (vx * cam.right[0] + vy * cam.right[1] + vz * cam.right[2])) / zc,
        y: height / 2 - (cam.focal * (vx * cam.up[0] + vy * cam.up[1] + vz * cam.up[2])) / zc,
        z: zc,
      }
    }

    function strokeSegment(ctx, a, b, color, width) {
      ctx.strokeStyle = color
      ctx.lineWidth = width
      ctx.beginPath()
      ctx.moveTo(a.x, a.y)
      ctx.lineTo(b.x, b.y)
      ctx.stroke()
    }

    function drawFloor(ctx, cam, palette, width, height) {
      const x0 = -0.36
      const x1 = 0.3
      const y0 = -0.3
      const y1 = 0.3
      const corners = [
        projectPoint([x0, y0, 0], cam, width, height),
        projectPoint([x1, y0, 0], cam, width, height),
        projectPoint([x1, y1, 0], cam, width, height),
        projectPoint([x0, y1, 0], cam, width, height),
      ]
      if (corners.every(Boolean)) {
        ctx.beginPath()
        ctx.moveTo(corners[0].x, corners[0].y)
        for (let i = 1; i < 4; i++) ctx.lineTo(corners[i].x, corners[i].y)
        ctx.closePath()
        ctx.fillStyle = palette.floorFill
        ctx.fill()
      }
      // A calm 10 cm grid: enough to read height/depth without visual noise.
      for (let x = x0; x <= x1 + 1e-9; x += 0.1) {
        const a = projectPoint([x, y0, 0], cam, width, height)
        const b = projectPoint([x, y1, 0], cam, width, height)
        if (a && b) strokeSegment(ctx, a, b, palette.grid, 1)
      }
      for (let y = y0; y <= y1 + 1e-9; y += 0.1) {
        const a = projectPoint([x0, y, 0], cam, width, height)
        const b = projectPoint([x1, y, 0], cam, width, height)
        if (a && b) strokeSegment(ctx, a, b, palette.grid, 1)
      }
      // The palm's vertical projection on the floor, to read height above the ground.
      const palm = projectPoint([-0.07, 0, 0], cam, width, height)
      if (palm) {
        ctx.fillStyle = palette.gridStrong
        ctx.beginPath()
        ctx.arc(palm.x, palm.y, 2.2, 0, Math.PI * 2)
        ctx.fill()
      }
    }

    function drawHand(ctx, cam, sample, traj, palette, width, height) {
      const n = traj.handBodies
      const bodies = sample.bodies
      const parents = traj.bodyParents || []
      const at = (i) => [bodies[i * 3], bodies[i * 3 + 1], bodies[i * 3 + 2]]
      const palmWorld = at(0)
      const palm = projectPoint(palmWorld, cam, width, height)
      if (!palm) return
      const palmDepth = palm.z
      const palmR = cam.focal * 0.028 / palmDepth
      // Wrist stub (forearm direction is +x in the world frame).
      const wristWorld = [palmWorld[0] + 0.075, palmWorld[1], palmWorld[2] - 0.002]
      const wrist = projectPoint(wristWorld, cam, width, height)
      if (wrist) {
        ctx.lineCap = 'round'
        strokeSegment(ctx, palm, wrist, palette.handEdge, Math.max(5, palmR * 2.1 + 2))
        strokeSegment(ctx, palm, wrist, palette.hand, Math.max(5, palmR * 2.1))
      }
      // Palm disc.
      ctx.fillStyle = palette.hand
      ctx.strokeStyle = palette.handEdge
      ctx.lineWidth = 1.25
      ctx.beginPath()
      ctx.ellipse(palm.x, palm.y, palmR * 1.32, palmR, 0, 0, Math.PI * 2)
      ctx.fill()
      ctx.stroke()

      // Finger bones, far to near.
      const bones = []
      for (let i = 0; i < n; i++) {
        const parent = Number(parents[i] || 0)
        if (parent < 1) continue
        const pi = parent - 1
        if (pi < 0 || pi >= n) continue
        const pa = projectPoint(at(pi), cam, width, height)
        const pb = projectPoint(at(i), cam, width, height)
        if (!pa || !pb) continue
        bones.push({ pa, pb, depth: (pa.z + pb.z) / 2, child: i })
      }
      bones.sort((a, b) => b.depth - a.depth)
      ctx.lineCap = 'round'
      for (const bone of bones) {
        const w = Math.max(2.4, Math.min(11, (cam.focal * 0.0105) / bone.depth))
        strokeSegment(ctx, bone.pa, bone.pb, palette.handEdge, w + 2)
        strokeSegment(ctx, bone.pa, bone.pb, palette.hand, w)
      }
      // Joints + fingertips.
      const tips = new Set([4, 9, 13, 17, 22])
      for (const bone of bones) {
        const tip = tips.has(bone.child)
        const r = Math.max(1.6, Math.min(6, (cam.focal * (tip ? 0.0085 : 0.0065)) / bone.pa.z))
        ctx.fillStyle = tip ? palette.nail : palette.joint
        ctx.strokeStyle = palette.handEdge
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.arc(bone.pb.x, bone.pb.y, r, 0, Math.PI * 2)
        ctx.fill()
        ctx.stroke()
      }
    }

    function drawPen(ctx, cam, sample, traj, palette, width, height) {
      const axis = axisFromQuat(sample.quat, traj._axis)
      const c = sample.pen
      const half = traj.penHalfLength || 0.115
      const radius = traj.penRadius || 0.008
      const p1 = [c[0] + axis[0] * half, c[1] + axis[1] * half, c[2] + axis[2] * half]
      const p2 = [c[0] - axis[0] * half, c[1] - axis[1] * half, c[2] - axis[2] * half]
      const a = projectPoint(p1, cam, width, height)
      const b = projectPoint(p2, cam, width, height)
      if (!a || !b) return
      // Soft shadow on the floor below the pen's centre.
      const floorPoint = projectPoint([c[0], c[1], 0], cam, width, height)
      if (floorPoint) {
        const s = Math.max(3, (cam.focal * 0.045) / floorPoint.z)
        ctx.fillStyle = palette.shadow
        ctx.beginPath()
        ctx.ellipse(floorPoint.x, floorPoint.y, s * 1.7, s * 0.55, 0, 0, Math.PI * 2)
        ctx.fill()
      }
      const depth = Math.max(0.08, (a.z + b.z) / 2)
      const rpx = Math.max(2.2, (cam.focal * radius) / depth)
      const bodyWidth = rpx * 2
      ctx.lineCap = 'round'
      strokeSegment(ctx, a, b, palette.penEdge, bodyWidth + 2.4)
      strokeSegment(ctx, a, b, palette.pen, bodyWidth)
      // A short highlight along the shaft.
      const hiStart = { x: a.x + (b.x - a.x) * 0.14, y: a.y + (b.y - a.y) * 0.14 }
      const hiEnd = { x: a.x + (b.x - a.x) * 0.72, y: a.y + (b.y - a.y) * 0.72 }
      ctx.save()
      ctx.globalAlpha = 0.5
      strokeSegment(ctx, hiStart, hiEnd, palette.penHi, Math.max(1, bodyWidth * 0.24))
      ctx.restore()
      // Mark the +axis end with a tiny cap dot so the rotation is readable.
      ctx.fillStyle = palette.penTip
      ctx.beginPath()
      ctx.arc(a.x, a.y, Math.max(1.2, rpx * 0.34), 0, Math.PI * 2)
      ctx.fill()
    }

    function drawScene(canvas, cssW, cssH, traj, time, cam, dark) {
      if (!canvas || !traj || cssW < 8 || cssH < 8) return
      const dpr = Math.min(2.5, (typeof window !== 'undefined' && window.devicePixelRatio) || 1)
      const pw = Math.max(1, Math.round(cssW * dpr))
      const ph = Math.max(1, Math.round(cssH * dpr))
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw
        canvas.height = ph
      }
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, cssW, cssH)
      const sample = traj._sample || (traj._sample = makeSample(traj))
      sampleTrajectory(traj, time, sample)
      const axisTmp = axisFromQuat(sample.quat, traj._axis)
      const half = traj.penHalfLength || 0.115
      const radius = traj.penRadius || 0.008
      const az = Math.abs(axisTmp[2])
      const penBottomZ = sample.pen[2] - radius * Math.sqrt(Math.max(0, 1 - az * az)) - half * az
      const cam3 = makeCamera(cam, sample.pen[2], cssW / cssH, cssH, sample.pen[0], sample.pen[1], penBottomZ)
      const palette = dark ? DARK_PALETTE : LIGHT_PALETTE
      drawFloor(ctx, cam3, palette, cssW, cssH)
      drawHand(ctx, cam3, sample, traj, palette, cssW, cssH)
      drawPen(ctx, cam3, sample, traj, palette, cssW, cssH)
    }

    /* ------------------------------------------------------------------ *
     * Trajectory cache (module level, survives tab switches)
     * ------------------------------------------------------------------ */

    const TRAJ_CACHE = new Map()
    const TRAJ_MAX = 6
    const TRAJ_INFLIGHT = new Map()

    function cacheTrajectory(key, traj) {
      TRAJ_CACHE.delete(key)
      TRAJ_CACHE.set(key, traj)
      while (TRAJ_CACHE.size > TRAJ_MAX) {
        const oldest = TRAJ_CACHE.keys().next().value
        TRAJ_CACHE.delete(oldest)
      }
    }

    function loadTrajectory(policyId, seed, hand) {
      const handId = hand && hand !== 'nominal' ? String(hand) : 'nominal'
      const key = policyId + ':' + seed + (handId === 'nominal' ? '' : ':' + handId)
      if (TRAJ_CACHE.has(key)) return Promise.resolve(TRAJ_CACHE.get(key))
      if (TRAJ_INFLIGHT.has(key)) return TRAJ_INFLIGHT.get(key)
      const url = '/trajectory?policy=' + encodeURIComponent(policyId) + '&seed=' + encodeURIComponent(String(seed))
        + (handId === 'nominal' ? '' : '&hand=' + encodeURIComponent(handId))
      const job = apiJson(url)
        .then((body) => {
          const traj = decodeTrajectory(body)
          cacheTrajectory(key, traj)
          return traj
        })
        .finally(() => { TRAJ_INFLIGHT.delete(key) })
      TRAJ_INFLIGHT.set(key, job)
      return job
    }

    /* ------------------------------------------------------------------ *
     * Small SVG marks (original artwork, no external assets)
     * ------------------------------------------------------------------ */

    function PenGlyph(props) {
      const size = props && props.size ? props.size : 16
      return h('svg', { width: size, height: size, viewBox: '0 0 20 20', fill: 'none', 'aria-hidden': 'true' },
        h('path', { d: 'M4.2 15.8 14.6 5.4', stroke: 'currentColor', strokeWidth: 2, strokeLinecap: 'round' }),
        h('path', { d: 'M12.9 3.7 16.3 7.1', stroke: 'currentColor', strokeWidth: 2, strokeLinecap: 'round' }),
        h('circle', { cx: 4.2, cy: 15.8, r: 1.5, fill: 'currentColor' }),
        h('path', { d: 'M3.4 17.2c1.4.6 2.8.2 3.6-.7', stroke: 'currentColor', strokeWidth: 1.4, strokeLinecap: 'round', opacity: 0.55 }),
      )
    }

    function PlayGlyph(props) {
      const playing = Boolean(props && props.playing)
      return h('svg', { width: 12, height: 12, viewBox: '0 0 12 12', fill: 'currentColor', 'aria-hidden': 'true' },
        playing
          ? h('g', null, h('rect', { x: 2, y: 1.5, width: 2.8, height: 9, rx: 0.8 }), h('rect', { x: 7.2, y: 1.5, width: 2.8, height: 9, rx: 0.8 }))
          : h('path', { d: 'M3 1.8v8.4c0 .5.55.8.98.55l6.9-4.2c.4-.25.4-.85 0-1.1L3.98 1.25C3.55 1 3 1.3 3 1.8Z' }),
      )
    }

    function ReplayGlyph() {
      return h('svg', { width: 12, height: 12, viewBox: '0 0 12 12', fill: 'none', 'aria-hidden': 'true' },
        h('path', { d: 'M10 6a4 4 0 1 1-1.2-2.85', stroke: 'currentColor', strokeWidth: 1.5, strokeLinecap: 'round' }),
        h('path', { d: 'M10 1.6v2.6H7.4', stroke: 'currentColor', strokeWidth: 1.5, strokeLinecap: 'round', strokeLinejoin: 'round' }),
      )
    }

    function StepGlyph(props) {
      const prev = props && props.dir === 'prev'
      return h('svg', { width: 12, height: 12, viewBox: '0 0 12 12', fill: 'none', 'aria-hidden': 'true' },
        h('path', { d: prev ? 'M7.6 2.4 4 6l3.6 3.6' : 'M4.4 2.4 8 6l-3.6 3.6', stroke: 'currentColor', strokeWidth: 1.6, strokeLinecap: 'round', strokeLinejoin: 'round' }),
      )
    }

    /* ------------------------------------------------------------------ *
     * Styles (host theme tokens only; Canvas palette is artwork)
     * ------------------------------------------------------------------ */

    const CSS = `
.psx-root {
  --psx-bg: var(--dsw-alias-bg-base, #ffffff);
  --psx-layer: var(--dsw-alias-bg-layer-1, #f7f8fa);
  --psx-layer2: var(--dsw-alias-bg-layer-2, #f1f3f6);
  --psx-line: var(--dsw-alias-border-l3, rgba(15, 23, 42, 0.14));
  --psx-line-soft: var(--dsw-alias-border-l2, rgba(15, 23, 42, 0.08));
  --psx-ink: var(--dsw-alias-label-primary, #1a1d24);
  --psx-ink2: var(--dsw-alias-label-secondary, #4b5563);
  --psx-ink3: var(--dsw-alias-label-tertiary, #8790a0);
  --psx-ok: var(--dsw-alias-state-success-primary, #16a34a);
  --psx-bad: var(--dsw-alias-state-error-primary, #dc2626);
  --psx-warn: var(--dsw-alias-state-warn-primary, #d97706);
  --psx-accent: var(--dsw-alias-brand-primary, #2563eb);
  --psx-hover: var(--dsw-alias-interactive-bg-hover, rgba(15, 23, 42, 0.055));
  --psx-active: var(--dsw-alias-interactive-bg-active, rgba(15, 23, 42, 0.09));
  --psx-radius: var(--dsw-radius-lg, 12px);
  --psx-radius-sm: var(--dsw-radius-md, 8px);
  --psx-radius-xs: var(--dsw-radius-sm, 6px);
  display: flex;
  flex: 1 1 auto;
  flex-direction: column;
  gap: 12px;
  box-sizing: border-box;
  height: 100%;
  min-height: 0;
  padding: 12px 12px 20px;
  overflow-x: hidden;
  overflow-y: auto;
  color: var(--psx-ink);
  background: var(--psx-bg);
  font-size: 13px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
.psx-root *, .psx-root *::before, .psx-root *::after { box-sizing: border-box; }
.psx-root button { font: inherit; color: inherit; }
.psx-root button:focus-visible, .psx-root input:focus-visible, .psx-root summary:focus-visible {
  outline: 2px solid var(--psx-accent);
  outline-offset: 2px;
}
.psx-head { display: flex; flex-direction: column; gap: 4px; padding: 2px 2px 0; }
.psx-title-row { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
.psx-logo {
  display: inline-flex; align-items: center; justify-content: center;
  width: 24px; height: 24px; border-radius: 7px;
  color: var(--psx-accent);
  background: color-mix(in srgb, var(--psx-accent) 12%, transparent);
}
.psx-title { margin: 0; font-size: 15px; font-weight: 600; line-height: 1.35; letter-spacing: 0.01em; }
.psx-badge {
  display: inline-flex; align-items: center; height: 20px; padding: 0 7px;
  border-radius: 999px; border: 0.5px solid var(--psx-line);
  color: var(--psx-ink2); background: var(--psx-layer);
  font-size: 11px; line-height: 1; white-space: nowrap;
}
.psx-badge-accent { color: var(--psx-accent); border-color: color-mix(in srgb, var(--psx-accent) 32%, transparent); background: color-mix(in srgb, var(--psx-accent) 8%, transparent); }
.psx-sub { margin: 0; color: var(--psx-ink2); font-size: 12px; line-height: 1.45; }
.psx-head-actions { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-top: 1px; }
.psx-verdict-chip {
  display: inline-flex; align-items: center; gap: 4px; height: 24px; padding: 0 9px;
  border-radius: 999px; border: 0.5px solid color-mix(in srgb, var(--psx-ok) 32%, transparent);
  background: color-mix(in srgb, var(--psx-ok) 8%, transparent);
  color: var(--psx-ok); font-size: 11.5px; font-weight: 600; line-height: 1; cursor: pointer;
}
@media (hover: hover) { .psx-verdict-chip:hover { background: color-mix(in srgb, var(--psx-ok) 15%, transparent); } }
.psx-card {
  display: flex; flex-direction: column; gap: 10px;
  padding: 12px; border-radius: var(--psx-radius);
  border: 0.5px solid var(--psx-line); background: var(--psx-layer);
}
.psx-card-flat { background: transparent; border-color: var(--psx-line-soft); }
.psx-tabs-card { gap: 10px; }
.psx-tabbar { display: flex; gap: 2px; padding: 2px; border-radius: var(--psx-radius-sm); background: var(--psx-layer2); }
.psx-tab {
  flex: 1 1 0; min-width: 0; display: inline-flex; align-items: center; justify-content: center; gap: 4px;
  height: 28px; padding: 0 5px; border: none; border-radius: var(--psx-radius-xs);
  background: transparent; color: var(--psx-ink2); font-size: 11.5px; font-weight: 500; line-height: 1; cursor: pointer; white-space: nowrap;
}
@media (hover: hover) { .psx-tab:hover { background: var(--psx-hover); } }
.psx-tab[aria-selected="true"] { background: var(--psx-bg); color: var(--psx-ink); font-weight: 600; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08); }
.psx-tab-label { overflow: hidden; text-overflow: ellipsis; }
.psx-tab-chip { font-size: 10.5px; color: var(--psx-ink3); font-variant-numeric: tabular-nums; font-weight: 400; }
.psx-tab[aria-selected="true"] .psx-tab-chip { color: var(--psx-ink2); }
.psx-tab-chip.is-ok { color: var(--psx-ok); }
.psx-tab-panel { display: flex; flex-direction: column; gap: 8px; }
.psx-tab-panel > .psx-card { border: 0; padding: 0; background: transparent; border-radius: 0; }
.psx-hand-pick { display: inline-flex; align-items: center; gap: 4px; }
.psx-select {
  height: 26px; max-width: 158px; padding: 0 5px; border-radius: var(--psx-radius-sm);
  border: 0.5px solid var(--psx-line); background: var(--psx-bg); color: var(--psx-ink);
  font-size: 11.5px; line-height: 1; cursor: pointer;
}
.psx-linkbtn {
  border: none; background: transparent; padding: 0; cursor: pointer;
  color: var(--psx-accent); font-size: 11px; line-height: 1.4; white-space: nowrap;
  text-decoration: underline; text-underline-offset: 2px;
}
.psx-replay-help { margin-top: 0; }
.psx-replay-help .psx-pose-note { margin: 0 0 4px; }
.psx-card-head { display: flex; align-items: center; justify-content: space-between; gap: 4px 8px; flex-wrap: wrap; }
.psx-card-head-left { display: flex; align-items: center; gap: 6px; min-width: 0; }
.psx-card-title { margin: 0; font-size: 13px; font-weight: 600; color: var(--psx-ink); letter-spacing: 0; line-height: 1.35; }
.psx-card-note { color: var(--psx-ink3); font-size: 11px; line-height: 1.45; }
.psx-step {
  flex: none; display: inline-flex; align-items: center; justify-content: center;
  width: 17px; height: 17px; border-radius: 50%;
  background: var(--psx-layer2); color: var(--psx-ink2);
  font-size: 10px; font-weight: 650; line-height: 1; font-variant-numeric: tabular-nums;
}
.psx-badge-soft { background: var(--psx-layer2); border-color: transparent; color: var(--psx-ink2); }
.psx-policy-list { display: flex; flex-direction: column; gap: 4px; }
.psx-policy {
  display: flex; align-items: center; gap: 8px; width: 100%;
  padding: 5px 8px; border-radius: var(--psx-radius-sm);
  border: 0.5px solid transparent; background: transparent;
  text-align: left; cursor: pointer; color: var(--psx-ink);
}
@media (hover: hover) { .psx-policy:hover { background: var(--psx-hover); } }
.psx-policy[aria-checked="true"] {
  background: var(--psx-bg);
  border-color: var(--psx-line);
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
}
.psx-radio {
  flex: none; width: 14px; height: 14px; border-radius: 50%;
  border: 1.5px solid var(--psx-ink3); display: inline-flex; align-items: center; justify-content: center;
}
.psx-policy[aria-checked="true"] .psx-radio { border-color: var(--psx-accent); }
.psx-policy[aria-checked="true"] .psx-radio::after {
  content: ''; width: 7px; height: 7px; border-radius: 50%; background: var(--psx-accent);
}
.psx-policy-text { display: flex; flex-direction: column; min-width: 0; flex: 1 1 auto; gap: 1px; }
.psx-policy-name { font-size: 12.5px; font-weight: 500; line-height: 1.35; overflow-wrap: anywhere; }
.psx-summary-strip {
  display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 6px;
  padding-top: 6px; border-top: 0.5px solid var(--psx-line-soft);
  font-size: 11px; color: var(--psx-ink2); line-height: 1.55;
}
.psx-summary-item { white-space: normal; }
.psx-summary-item strong { font-size: 12px; font-weight: 650; color: var(--psx-ink); font-variant-numeric: tabular-nums; }
.psx-summary-item strong.is-ok { color: var(--psx-ok); }
.psx-summary-item strong.is-bad { color: var(--psx-bad); }
.psx-summary-sep { color: var(--psx-ink3); }
.psx-muted { color: var(--psx-ink3); font-weight: 400; }
.psx-policy-meta { font-size: 11px; color: var(--psx-ink3); line-height: 1.35; }
.psx-policy-right { flex: none; display: flex; flex-direction: column; align-items: flex-end; gap: 1px; }
.psx-policy-rate { font-size: 13px; font-weight: 600; font-variant-numeric: tabular-nums; }
.psx-policy-count { font-size: 11px; color: var(--psx-ink3); font-variant-numeric: tabular-nums; }
.psx-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }
.psx-stat {
  display: flex; flex-direction: column; gap: 1px; min-width: 0;
  padding: 7px 8px; border-radius: var(--psx-radius-sm);
  border: 0.5px solid var(--psx-line-soft); background: var(--psx-bg);
}
.psx-stat-label { font-size: 11px; color: var(--psx-ink3); line-height: 1.35; }
.psx-stat-value { font-size: 17px; font-weight: 650; line-height: 1.25; letter-spacing: -0.01em; font-variant-numeric: tabular-nums; }
.psx-stat-sub { font-size: 11px; color: var(--psx-ink2); line-height: 1.35; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.psx-stat-value.is-ok { color: var(--psx-ok); }
.psx-stat-value.is-bad { color: var(--psx-bad); }
.psx-replay-card { gap: 8px; }
.psx-replay-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.psx-replay-head-left { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
.psx-seed-chip { display: inline-flex; align-items: center; gap: 5px; font-size: 12px; font-weight: 600; font-variant-numeric: tabular-nums; }
.psx-result {
  display: inline-flex; align-items: center; height: 19px; padding: 0 7px; border-radius: 999px;
  font-size: 11px; font-weight: 700; letter-spacing: 0.03em; line-height: 1;
}
.psx-result.is-pass { color: var(--psx-ok); background: color-mix(in srgb, var(--psx-ok) 14%, transparent); }
.psx-result.is-fail { color: var(--psx-bad); background: color-mix(in srgb, var(--psx-bad) 14%, transparent); }
.psx-canvas-wrap {
  position: relative; width: 100%; height: 300px; overflow: hidden;
  border-radius: var(--psx-radius-sm); border: 0.5px solid var(--psx-line-soft);
  background:
    radial-gradient(120% 90% at 50% 8%, color-mix(in srgb, var(--psx-accent) 6%, transparent), transparent 62%),
    var(--psx-bg);
  touch-action: none;
}
.psx-canvas { display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }
.psx-canvas:active { cursor: grabbing; }
.psx-canvas-overlay {
  position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 8px; padding: 14px; text-align: center; overflow-wrap: anywhere;
  background: color-mix(in srgb, var(--psx-bg) 82%, transparent);
  -webkit-backdrop-filter: blur(2px); backdrop-filter: blur(2px);
  color: var(--psx-ink2); font-size: 12px;
}
.psx-canvas-overlay.is-error {
  color: var(--psx-bad); justify-content: flex-start; overflow-y: auto;
  padding-top: 18px; text-align: left; align-items: stretch;
}
.psx-canvas-overlay.is-error .psx-btn { align-self: flex-start; }
.psx-overlay-error { display: block; max-width: 100%; white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; font-size: 11.5px; line-height: 1.5; }
/* End-of-playback window: 上一个 / 重播 / 下一个 — floats at the bottom of the
   canvas so the final pose stays visible; backdrop is click-through. */
.psx-end-overlay { position: absolute; inset: 0; display: flex; align-items: flex-end; justify-content: center; padding: 10px; pointer-events: none; z-index: 2; }
.psx-end-card {
  pointer-events: auto; display: flex; flex-direction: column; align-items: center; gap: 6px;
  padding: 8px 10px 9px; border-radius: 10px; border: 0.5px solid var(--psx-line);
  background: color-mix(in srgb, var(--psx-bg) 90%, transparent);
  -webkit-backdrop-filter: blur(8px); backdrop-filter: blur(8px);
  box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
}
.psx-end-title { font-size: 10.5px; color: var(--psx-ink3); line-height: 1; letter-spacing: 0.02em; }
.psx-end-actions { display: flex; align-items: center; gap: 6px; }
.psx-end-btn { height: 28px; padding: 0 8px; font-size: 11px; gap: 3px; }
.psx-canvas-hud {
  position: absolute; left: 8px; top: 8px; right: 8px;
  display: flex; align-items: flex-start; justify-content: space-between; gap: 6px;
  pointer-events: none;
}
.psx-hud-left { display: inline-flex; align-items: center; gap: 4px; flex-wrap: wrap; }
.psx-hud-chip.is-hand { color: var(--psx-accent); border-color: color-mix(in srgb, var(--psx-accent) 32%, transparent); }
.psx-hud-chip {
  display: inline-flex; align-items: center; gap: 4px; height: 21px; padding: 0 7px;
  border-radius: 999px; border: 0.5px solid var(--psx-line-soft);
  background: color-mix(in srgb, var(--psx-bg) 84%, transparent);
  -webkit-backdrop-filter: blur(4px); backdrop-filter: blur(4px);
  color: var(--psx-ink2); font-size: 11px; line-height: 1; font-variant-numeric: tabular-nums;
}
.psx-hud-chip.is-pass { color: var(--psx-ok); font-weight: 700; }
.psx-hud-chip.is-fail { color: var(--psx-bad); font-weight: 700; }
.psx-hud-hint {
  position: absolute; left: 8px; bottom: 7px; right: 8px;
  display: flex; justify-content: space-between; gap: 8px; pointer-events: none;
  color: var(--psx-ink3); font-size: 11px; line-height: 1.3;
}
.psx-hud-hint span {
  padding: 1px 5px; border-radius: 5px;
  background: color-mix(in srgb, var(--psx-bg) 72%, transparent);
  -webkit-backdrop-filter: blur(3px); backdrop-filter: blur(3px);
}
.psx-spinner {
  width: 18px; height: 18px; border-radius: 50%;
  border: 2px solid color-mix(in srgb, var(--psx-ink3) 32%, transparent);
  border-top-color: var(--psx-accent);
  animation: psx-spin 0.85s linear infinite;
}
@keyframes psx-spin { to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { .psx-spinner { animation-duration: 2.4s; } }
.psx-progress { width: 64%; max-width: 220px; height: 3px; border-radius: 999px; overflow: hidden; background: color-mix(in srgb, var(--psx-ink3) 22%, transparent); }
.psx-progress::after {
  content: ''; display: block; width: 42%; height: 100%; border-radius: 999px; background: var(--psx-accent);
  animation: psx-slide 1.15s ease-in-out infinite;
}
@keyframes psx-slide { 0% { transform: translateX(-110%); } 100% { transform: translateX(260%); } }
@media (prefers-reduced-motion: reduce) { .psx-progress::after { animation: none; width: 100%; } }
.psx-transport { display: flex; align-items: center; gap: 6px; }
.psx-btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 4px;
  height: 28px; padding: 0 9px; border-radius: var(--psx-radius-sm);
  border: 0.5px solid var(--psx-line); background: var(--psx-bg);
  color: var(--psx-ink); font-size: 12px; line-height: 1; cursor: pointer; white-space: nowrap;
}
@media (hover: hover) { .psx-btn:hover:not(:disabled) { background: var(--psx-hover); } }
.psx-btn:active:not(:disabled) { background: var(--psx-active); }
.psx-btn:disabled { opacity: 0.45; cursor: not-allowed; }
.psx-btn.is-primary { background: var(--dsw-alias-button-primary-fill, var(--psx-accent)); color: var(--dsw-alias-label-primary-foreground, #ffffff); border-color: transparent; }
@media (hover: hover) { .psx-btn.is-primary:hover:not(:disabled) { background: var(--dsw-alias-button-primary-hover, #1d4ed8); } }
.psx-btn-icon { width: 28px; padding: 0; }
.psx-scrub { flex: 1 1 auto; min-width: 60px; height: 20px; accent-color: var(--psx-accent); cursor: pointer; margin: 0; }
.psx-time { flex: none; min-width: 70px; text-align: right; font-size: 11px; color: var(--psx-ink2); font-variant-numeric: tabular-nums; white-space: nowrap; }
.psx-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.psx-row-label { color: var(--psx-ink3); font-size: 11px; margin-right: 1px; }
.psx-seg { display: inline-flex; padding: 2px; gap: 2px; border-radius: var(--psx-radius-sm); background: var(--psx-layer2); }
.psx-seg-btn {
  height: 24px; padding: 0 8px; border: none; border-radius: var(--psx-radius-xs);
  background: transparent; color: var(--psx-ink2); font-size: 11.5px; line-height: 1; cursor: pointer; white-space: nowrap;
}
@media (hover: hover) { .psx-seg-btn:hover { background: var(--psx-hover); } }
.psx-seg-btn[aria-pressed="true"] { background: var(--psx-bg); color: var(--psx-ink); font-weight: 600; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08); }
.psx-metrics { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 5px 8px; padding-top: 2px; }
.psx-metric { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
.psx-metric-k { color: var(--psx-ink3); font-size: 11px; line-height: 1.35; }
.psx-metric-v { color: var(--psx-ink); font-size: 12.5px; font-weight: 500; line-height: 1.4; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.psx-metric-v .psx-muted { color: var(--psx-ink3); font-weight: 400; }
.psx-metric-v.is-ok { color: var(--psx-ok); }
.psx-metric-v.is-bad { color: var(--psx-bad); }
.psx-failnote {
  display: flex; gap: 6px; align-items: flex-start; padding: 6px 8px;
  border-radius: var(--psx-radius-sm); font-size: 11.5px; line-height: 1.45;
  color: var(--psx-bad); background: color-mix(in srgb, var(--psx-bad) 8%, transparent);
  border: 0.5px solid color-mix(in srgb, var(--psx-bad) 22%, transparent);
}
.psx-pose-note { color: var(--psx-ink3); font-size: 11px; line-height: 1.45; }
.psx-live-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.psx-live-btn { height: 28px; }
.psx-live-msg { font-size: 11px; color: var(--psx-ink2); line-height: 1.4; align-self: center; overflow-wrap: anywhere; }
.psx-live-msg.is-ok { color: var(--psx-ok); }
.psx-live-msg.is-bad { color: var(--psx-bad); }
/* Pen x hand matrix: a strict 3 x 6 grid — fixed 44 px rows, 34 px header,
   64 px row-label column + six equal columns, 38 px cell boxes, 0.5 px row rules. */
.psx-matrix-card { gap: 8px; }
.psx-matrix-wrap { overflow-x: auto; }
.psx-mx-table { width: 100%; min-width: 240px; border-collapse: collapse; table-layout: fixed; }
.psx-mx-table th, .psx-mx-table td { padding: 0; }
.psx-mx-col-label { width: 64px; }
.psx-mx-table th:first-child, .psx-mx-table td:first-child { width: 64px; }
.psx-mx-table thead th { height: 34px; vertical-align: bottom; padding: 0 1px 6px; }
.psx-mx-corner { width: 64px; text-align: left; font-size: 10px; font-weight: 500; color: var(--psx-ink3); padding: 0 0 8px 2px !important; letter-spacing: 0.02em; }
.psx-mx-col {
  display: flex; flex-direction: column; align-items: center; justify-content: flex-end; gap: 0;
  width: 100%; height: 30px; padding: 0; border: none; border-radius: 6px; background: transparent;
  cursor: pointer; text-align: center; line-height: 1.2;
}
@media (hover: hover) { .psx-mx-col:hover { background: var(--psx-hover); } }
.psx-mx-col-name { font-size: 10px; font-weight: 500; color: var(--psx-ink2); white-space: nowrap; letter-spacing: -0.01em; }
.psx-mx-col-id { font-size: 10.5px; font-weight: 600; color: var(--psx-ink2); line-height: 1.15; white-space: nowrap; }
.psx-mx-col-id.is-base { font-size: 9.5px; font-weight: 500; color: var(--psx-ink3); }
.psx-mx-col.is-active .psx-mx-col-name, .psx-mx-col.is-active .psx-mx-col-id { color: var(--psx-accent); }
.psx-mx-table tbody tr { height: 44px; border-top: 0.5px solid var(--psx-line-soft); }
.psx-mx-table tbody tr:last-child { border-bottom: 0.5px solid var(--psx-line-soft); }
.psx-mx-table tbody th { text-align: left; padding: 3px 0; }
.psx-mx-table tbody td { padding: 3px 1px; vertical-align: middle; }
.psx-mx-row {
  display: flex; flex-direction: column; align-items: flex-start; justify-content: center; gap: 0;
  width: 100%; height: 38px; padding: 0 2px; border: none; border-radius: 6px; background: transparent;
  cursor: pointer; text-align: left; line-height: 1.2;
}
@media (hover: hover) { .psx-mx-row:hover { background: var(--psx-hover); } }
.psx-mx-row-top { font-size: 11px; font-weight: 600; color: var(--psx-ink2); white-space: nowrap; }
.psx-mx-row-mid { font-size: 9px; color: var(--psx-ink2); white-space: nowrap; letter-spacing: -0.01em; }
.psx-mx-row-sub { font-size: 8px; color: var(--psx-ink3); font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; letter-spacing: -0.01em; white-space: nowrap; }
.psx-mx-row.is-active .psx-mx-row-top, .psx-mx-row.is-active .psx-mx-row-mid { color: var(--psx-accent); }
.psx-mx-cell {
  display: flex; align-items: center; justify-content: center;
  width: 100%; height: 38px; padding: 0 1px; border: none; border-radius: 7px;
  background: transparent; cursor: pointer; line-height: 1; font-variant-numeric: tabular-nums;
}
@media (hover: hover) { .psx-mx-cell:hover { background: var(--psx-hover); } }
.psx-mx-rate { font-size: 11.5px; font-weight: 650; letter-spacing: -0.02em; color: var(--psx-ink); }
.psx-mx-cell.is-high .psx-mx-rate { color: var(--psx-ok); }
.psx-mx-cell.is-some .psx-mx-rate { color: var(--psx-warn); }
.psx-mx-cell.is-zero .psx-mx-rate { color: var(--psx-ink3); font-weight: 600; }
.psx-mx-cell.is-sel { background: color-mix(in srgb, var(--psx-accent) 7%, transparent); box-shadow: inset 0 0 0 1.5px color-mix(in srgb, var(--psx-accent) 62%, transparent); }
.psx-matrix-current { font-size: 11px; color: var(--psx-ink2); line-height: 1.45; overflow-wrap: anywhere; }
.psx-matrix-current strong { color: var(--psx-ink); font-weight: 600; }
.psx-matrix-hint { margin-top: 0; }
.psx-grid-section { display: flex; flex-direction: column; gap: 8px; border-top: 0.5px solid var(--psx-line-soft); padding-top: 10px; margin-top: 2px; }
.psx-grid-head { display: flex; align-items: center; justify-content: space-between; gap: 4px 8px; flex-wrap: wrap; }
.psx-grid-head-left { display: flex; align-items: baseline; gap: 6px; flex-wrap: wrap; min-width: 0; }
.psx-section-title { margin: 0; font-size: 12px; font-weight: 600; color: var(--psx-ink); letter-spacing: 0; line-height: 1.35; }
.psx-grid-combo { font-size: 11px; color: var(--psx-ink2); line-height: 1.4; overflow-wrap: anywhere; }
.psx-grid-block { display: flex; flex-direction: column; gap: 6px; }
.psx-grid-hint { color: var(--psx-ink3); font-size: 11px; line-height: 1.4; }
.psx-btn-sm { height: 26px; padding: 0 8px; font-size: 11px; gap: 4px; }

/* GitHub-contribution-heatmap style: ~10 px squares with 3 px gaps, auto-filling
   the pane width (128 cells wrap into 4-7 rows depending on sidebar width). */
.psx-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(10px, 1fr)); gap: 3px; }
.psx-cell {
  position: relative; width: 100%; height: auto; min-width: 0; min-height: 0; aspect-ratio: 1 / 1;
  padding: 0; border-radius: 2px;
  border: 1px solid transparent; cursor: pointer; background: transparent;
}
.psx-cell::after {
  content: ''; position: absolute; inset: 0; border-radius: 2px;
  background: currentColor; opacity: 0.82;
}
.psx-cell.is-pass { color: var(--psx-ok); background: color-mix(in srgb, var(--psx-ok) 16%, transparent); }
.psx-cell.is-fail { color: var(--psx-bad); background: color-mix(in srgb, var(--psx-bad) 18%, transparent); }
.psx-cell.is-other { color: var(--psx-ink3); background: color-mix(in srgb, var(--psx-ink3) 12%, transparent); }
@media (hover: hover) { .psx-cell:hover { border-color: var(--psx-ink2); } }
.psx-cell.is-sel { outline: 1.5px solid var(--psx-ink); outline-offset: 1px; z-index: 1; }
.psx-cell.is-sel::after { opacity: 1; }
.psx-grid-legend { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; color: var(--psx-ink3); font-size: 11px; }
.psx-legend-item { display: inline-flex; align-items: center; gap: 4px; }
.psx-swatch { width: 9px; height: 9px; border-radius: 2px; display: inline-block; }
.psx-swatch.is-pass { background: var(--psx-ok); opacity: 0.78; }
.psx-swatch.is-fail { background: var(--psx-bad); opacity: 0.82; }
.psx-swatch.is-sel { background: transparent; border: 2px solid var(--psx-ink); }
.psx-fail-list { display: flex; flex-direction: column; gap: 4px; }
.psx-fail-chips { display: flex; flex-wrap: wrap; gap: 4px; }
.psx-fail-chip {
  display: inline-flex; align-items: center; gap: 4px; height: 22px; padding: 0 6px;
  border-radius: var(--psx-radius-xs); border: 0.5px solid var(--psx-line-soft);
  background: var(--psx-bg); cursor: pointer; line-height: 1; font-variant-numeric: tabular-nums;
}
@media (hover: hover) { .psx-fail-chip:hover { background: var(--psx-hover); } }
.psx-fail-chip.is-sel { border-color: var(--psx-bad); background: color-mix(in srgb, var(--psx-bad) 8%, transparent); }
.psx-fail-seed { font-size: 11px; font-weight: 600; }
.psx-fail-meta { font-size: 10.5px; color: var(--psx-ink2); }
.psx-audit-verdict {
  display: flex; align-items: flex-start; gap: 7px; padding: 8px 9px;
  border-radius: var(--psx-radius-sm); font-size: 12.5px; font-weight: 600; line-height: 1.45;
  color: var(--psx-ok); background: color-mix(in srgb, var(--psx-ok) 10%, transparent);
  border: 0.5px solid color-mix(in srgb, var(--psx-ok) 28%, transparent);
}
.psx-audit-intro { margin: 0; color: var(--psx-ink2); font-size: 12px; line-height: 1.55; }
.psx-audit-list { display: flex; flex-direction: column; gap: 8px; margin: 0; padding: 0; list-style: none; }
.psx-audit-item { display: flex; gap: 7px; align-items: flex-start; }
.psx-audit-mark {
  flex: none; display: inline-flex; align-items: center; justify-content: center;
  width: 16px; height: 16px; margin-top: 1px; border-radius: 50%; font-size: 10px; font-weight: 700; line-height: 1;
}
.psx-audit-mark.is-ok { color: var(--psx-ok); background: color-mix(in srgb, var(--psx-ok) 14%, transparent); }
.psx-audit-mark.is-note { color: var(--psx-warn); background: color-mix(in srgb, var(--psx-warn) 14%, transparent); }
.psx-audit-body { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.psx-audit-title { font-size: 12.5px; font-weight: 600; line-height: 1.4; }
.psx-audit-detail { font-size: 12px; color: var(--psx-ink2); line-height: 1.55; overflow-wrap: anywhere; }
.psx-audit-sources { color: var(--psx-ink3); font-size: 11px; line-height: 1.45; }
.psx-details { border-top: 0.5px solid var(--psx-line-soft); padding-top: 7px; }
.psx-details > summary {
  cursor: pointer; list-style: none; display: flex; align-items: center; gap: 5px;
  color: var(--psx-ink2); font-size: 12px; font-weight: 500; line-height: 1.5; user-select: none;
}
.psx-details > summary::-webkit-details-marker { display: none; }
.psx-details > summary::before {
  content: '▸'; color: var(--psx-ink3); font-size: 10px; width: 10px; display: inline-block;
  transition: transform 0.12s ease;
}
.psx-details[open] > summary::before { transform: rotate(90deg); }
.psx-details-meta { color: var(--psx-ink3); font-size: 11px; margin-left: auto; text-align: right; }
.psx-code {
  margin: 7px 0 0; padding: 8px 9px; border-radius: var(--psx-radius-sm);
  border: 0.5px solid var(--psx-line-soft); background: var(--psx-bg);
  color: var(--psx-ink); font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 11px; line-height: 1.55; white-space: pre-wrap; overflow-wrap: anywhere;
  max-height: 180px; overflow-y: auto;
}
.psx-robust-rows { display: flex; flex-direction: column; gap: 9px; margin-top: 2px; }
.psx-robust-row { display: flex; flex-direction: column; gap: 4px; }
.psx-robust-head { display: flex; align-items: baseline; flex-wrap: wrap; gap: 3px 10px; }
.psx-robust-name { font-size: 12px; font-weight: 600; }
.psx-robust-metric { font-size: 11px; color: var(--psx-ink2); font-variant-numeric: tabular-nums; }
.psx-robust-metric.is-key { color: var(--psx-ink); font-weight: 600; }
.psx-robust-hands { display: flex; flex-wrap: wrap; gap: 4px; }
.psx-robust-hand {
  display: inline-flex; align-items: center; height: 18px; padding: 0 5px; border-radius: 4px;
  border: 0.5px solid var(--psx-line-soft); font-size: 10.5px; color: var(--psx-ink2);
  font-variant-numeric: tabular-nums; line-height: 1;
}
.psx-robust-hand.is-pass { color: var(--psx-ok); border-color: color-mix(in srgb, var(--psx-ok) 40%, transparent); }
.psx-robust-hand { background: transparent; }
.psx-hand-note {
  display: flex; align-items: baseline; justify-content: space-between; gap: 6px; flex-wrap: wrap;
  padding: 5px 7px; border-radius: var(--psx-radius-sm); background: var(--psx-layer2);
  color: var(--psx-ink2); font-size: 11px; line-height: 1.45;
}
.psx-seed-chip.is-hand { color: var(--psx-ink2); font-weight: 500; font-size: 11px; }
.psx-robust-verdict { color: var(--psx-ink2); }
.psx-robust-sweep { margin-top: 2px; }
.psx-robust-sweep-rows { display: flex; flex-wrap: wrap; gap: 3px 12px; padding-top: 6px; }
.psx-robust-sweep-row { display: inline-flex; align-items: baseline; gap: 5px; font-size: 11px; }
.psx-robust-sweep-a { color: var(--psx-ink3); }
.psx-robust-sweep-meta { color: var(--psx-ink2); font-variant-numeric: tabular-nums; }
.psx-phys-list { display: flex; flex-direction: column; gap: 6px; margin: 8px 0 0; padding: 0; }
.psx-phys-row { display: grid; grid-template-columns: 56px minmax(0, 1fr); gap: 8px; align-items: start; }
.psx-phys-k { color: var(--psx-ink3); font-size: 11px; line-height: 1.55; font-weight: 500; }
.psx-phys-v { margin: 0; color: var(--psx-ink2); font-size: 11.5px; line-height: 1.55; overflow-wrap: anywhere; }
.psx-note { margin: 0; color: var(--psx-ink3); font-size: 11px; line-height: 1.5; overflow-wrap: anywhere; }
.psx-note code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; }
.psx-footer { display: flex; flex-direction: column; gap: 2px; padding: 2px 2px 0; color: var(--psx-ink3); font-size: 11px; line-height: 1.5; overflow-wrap: anywhere; }
.psx-error-box {
  display: flex; flex-direction: column; align-items: flex-start; gap: 6px; padding: 10px;
  border-radius: var(--psx-radius-sm); border: 0.5px solid color-mix(in srgb, var(--psx-bad) 28%, transparent);
  background: color-mix(in srgb, var(--psx-bad) 7%, transparent); color: var(--psx-bad); font-size: 12px; line-height: 1.5;
}
.psx-empty { padding: 16px 10px; text-align: center; color: var(--psx-ink2); font-size: 12px; }
.psx-sr { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0; }
.psx-chip { font-weight: 500; }
@media (max-width: 300px) {
  .psx-mx-rate { font-size: 10px; letter-spacing: -0.03em; }
  .psx-mx-col-name { font-size: 9px; }
  .psx-mx-row-sub { font-size: 7px; }
}
@media (max-width: 340px) {
  .psx-canvas-wrap { height: 250px; }
  .psx-tab { font-size: 11px; padding: 0 3px; }
  .psx-mx-col-label { width: 58px; }
  .psx-mx-table th:first-child, .psx-mx-table td:first-child, .psx-mx-corner { width: 58px; }
  .psx-mx-row-top { font-size: 10.5px; }
  .psx-mx-row-mid { font-size: 8px; letter-spacing: -0.01em; }
  .psx-mx-row-sub { font-size: 7.5px; }
  .psx-mx-rate { font-size: 10.5px; }
  .psx-mx-col-name { font-size: 9.5px; }
  .psx-mx-col-id { font-size: 10px; }
}
`

    /* ------------------------------------------------------------------ *
     * TrajectoryView — fetch + playback + canvas + transport
     * ------------------------------------------------------------------ */

    function TrajectoryView(props) {
      const t = props.t
      const locale = currentLocale(props)
      const policy = props.policy
      const seed = props.seed
      const hand = props.hand || 'nominal'
      const dark = useDarkTheme()
      const injectedTraj = props && props.__traj ? props.__traj : null
      // Lazy replay: nothing is fetched until the canvas is near the viewport.
      const [inView, setInView] = useState(Boolean(injectedTraj))
      const [onScreen, setOnScreen] = useState(Boolean(injectedTraj))
      const onScreenRef = useRef(Boolean(injectedTraj))
      const [phase, setPhase] = useState(injectedTraj ? 'ready' : 'idle')
      const [ended, setEnded] = useState(Boolean(props.__ended))
      const [error, setError] = useState('')
      const [traj, setTraj] = useState(injectedTraj || null)
      const [time, setTime] = useState(0)
      const [playing, setPlaying] = useState(false)
      const [speed, setSpeed] = useState(4)
      const [viewName, setViewName] = useState('three')
      const [retryTick, setRetryTick] = useState(0)

      const canvasRef = useRef(null)
      const wrapRef = useRef(null)
      const sizeRef = useRef({ w: 0, h: 0 })
      const trajRef = useRef(injectedTraj || null)
      const timeRef = useRef(0)
      const darkRef = useRef(dark)
      const camRef = useRef({ yaw: VIEW_PRESETS.three.yaw, pitch: VIEW_PRESETS.three.pitch, zoom: VIEW_PRESETS.three.zoom })
      const playingRef = useRef(false)
      const speedRef = useRef(4)
      const dragRef = useRef(null)
      darkRef.current = dark
      playingRef.current = playing
      speedRef.current = speed
      onScreenRef.current = onScreen

      /* Lazy loading: only the selected (pen, hand, seed) clip is fetched, and
         only once the canvas is near the viewport.  Nothing is prefetched for
         the other cells; rapid matrix clicks are debounced to the final pick. */
      useEffect(() => {
        if (injectedTraj) return undefined
        const target = wrapRef.current
        if (!target) return undefined
        if (typeof IntersectionObserver !== 'function') {
          setInView(true)
          setOnScreen(true)
          return undefined
        }
        const io = new IntersectionObserver((entries) => {
          for (const entry of entries) {
            setOnScreen(entry.isIntersecting)
            if (entry.isIntersecting) setInView(true)
          }
        }, { root: null, rootMargin: '180px 0px', threshold: 0.01 })
        io.observe(target)
        return () => { try { io.disconnect() } catch { /* ignore */ } }
      }, [injectedTraj])

      useEffect(() => {
        if (!onScreen && playingRef.current) setPlaying(false)
      }, [onScreen])

      useEffect(() => {
        if (injectedTraj || !inView) return undefined
        let alive = true
        setPhase('loading')
        setEnded(false)
        setError('')
        setPlaying(false)
        timeRef.current = 0
        setTime(0)
        setTraj(null)
        trajRef.current = null
        const timer = setTimeout(() => {
          loadTrajectory(policy.id, seed, hand)
            .then((next) => {
              if (!alive) return
              trajRef.current = next
              setTraj(next)
              const startAt = clipStartOf(next)
              const clipLen = playEndOf(next) - startAt
              timeRef.current = startAt
              setTime(startAt)
              setSpeed(clipLen <= 3 ? 1 : 4)
              setPhase('ready')
              setPlaying(onScreenRef.current !== false)
            })
            .catch((err) => {
              if (!alive) return
              setPhase('error')
              setError(err && err.message ? err.message : String(err))
            })
        }, 180)
        return () => { alive = false; clearTimeout(timer) }
      }, [policy.id, seed, retryTick, injectedTraj, hand, inView, props.restartTick, props.reloadTick])

      const start = traj ? clipStartOf(traj) : 0
      const end = traj ? playEndOf(traj) : 0
      const hitTime = traj ? traj.hitTime : null
      const touched = Boolean(traj && traj.touched)
      const touchTime = traj ? traj.touchTime : null
      const passed = Boolean(traj && traj.passed)

      /* Canvas sizing + drawing. */
      const drawNow = useCallback(() => {
        const canvas = canvasRef.current
        const size = sizeRef.current
        const tr = trajRef.current
        if (!canvas || !tr || size.w < 8 || size.h < 8) return
        drawScene(canvas, size.w, size.h, tr, timeRef.current, camRef.current, darkRef.current)
      }, [])

      useEffect(() => {
        const wrap = wrapRef.current
        if (!wrap) return undefined
        const measure = () => {
          const rect = wrap.getBoundingClientRect()
          const w = Math.max(0, Math.round(rect.width))
          const h = Math.max(0, Math.round(rect.height))
          sizeRef.current = { w, h }
          drawNow()
        }
        measure()
        let ro = null
        try {
          ro = new ResizeObserver(measure)
          ro.observe(wrap)
        } catch { ro = null }
        window.addEventListener('resize', measure)
        return () => {
          try { if (ro) ro.disconnect() } catch { /* ignore */ }
          window.removeEventListener('resize', measure)
        }
      }, [drawNow])

      useEffect(() => {
        timeRef.current = time
        drawNow()
      }, [time, traj, dark, drawNow])

      /* Playback loop. */
      useEffect(() => {
        if (!playing || phase !== 'ready' || !trajRef.current) return undefined
        let raf = 0
        let last = typeof performance !== 'undefined' ? performance.now() : Date.now()
        const limit = playEndOf(trajRef.current)
        const tick = (now) => {
          const tr = trajRef.current
          if (!tr) return
          const dt = Math.min(0.12, Math.max(0, (now - last) / 1000))
          last = now
          let next = timeRef.current + dt * speedRef.current
          if (next >= limit) {
            next = limit
            timeRef.current = next
            setTime(next)
            setPlaying(false)
            setEnded(true)
            return
          }
          timeRef.current = next
          setTime(next)
          raf = requestAnimationFrame(tick)
        }
        raf = requestAnimationFrame(tick)
        return () => cancelAnimationFrame(raf)
      }, [playing, phase])

      const togglePlay = useCallback(() => {
        if (phase !== 'ready') return
        if (playingRef.current) { setPlaying(false); return }
        setEnded(false)
        if (timeRef.current >= end - 0.01) { timeRef.current = start; setTime(start) }
        setPlaying(true)
      }, [phase, end, start])

      const restart = useCallback(() => {
        if (phase !== 'ready') return
        setEnded(false)
        timeRef.current = start
        setTime(start)
        setPlaying(true)
      }, [phase, start])

      const scrubTo = useCallback((value) => {
        setEnded(false)
        const next = Math.max(start, Math.min(end, Number(value)))
        timeRef.current = next
        setTime(next)
        setPlaying(false)
      }, [start, end])

      const applyView = useCallback((name) => {
        const preset = VIEW_PRESETS[name] || VIEW_PRESETS.three
        camRef.current = { yaw: preset.yaw, pitch: preset.pitch, zoom: preset.zoom }
        setViewName(name)
        drawNow()
      }, [drawNow])

      /* Pointer orbit + wheel zoom (native listeners: React wheel is passive). */
      useEffect(() => {
        const canvas = canvasRef.current
        if (!canvas) return undefined
        const onWheel = (event) => {
          // Plain wheel keeps scrolling the sidebar page; ⌘/Ctrl+wheel (and a
          // trackpad pinch, which arrives with ctrlKey) zooms the 3D view.
          if (!(event.ctrlKey || event.metaKey)) return
          event.preventDefault()
          const current = camRef.current
          const factor = Math.exp(-event.deltaY * 0.0016)
          camRef.current = { yaw: current.yaw, pitch: current.pitch, zoom: Math.max(0.55, Math.min(2.8, current.zoom * factor)) }
          setViewName('custom')
          drawNow()
        }
        canvas.addEventListener('wheel', onWheel, { passive: false })
        return () => canvas.removeEventListener('wheel', onWheel)
      }, [drawNow])

      const zoomBy = useCallback((factor) => {
        const current = camRef.current
        camRef.current = { yaw: current.yaw, pitch: current.pitch, zoom: Math.max(0.55, Math.min(2.8, current.zoom * factor)) }
        setViewName('custom')
        drawNow()
      }, [drawNow])

      const onPointerDown = useCallback((event) => {
        if (event.isPrimary === false) return
        if (event.button !== undefined && event.button !== 0) return
        try { event.currentTarget.setPointerCapture(event.pointerId) } catch { /* ignore */ }
        dragRef.current = { x: event.clientX, y: event.clientY, yaw: camRef.current.yaw, pitch: camRef.current.pitch }
      }, [])

      const onPointerMove = useCallback((event) => {
        if (event.isPrimary === false) return
        const drag = dragRef.current
        if (!drag) return
        const dx = event.clientX - drag.x
        const dy = event.clientY - drag.y
        const nextYaw = drag.yaw - dx * 0.0085
        const nextPitch = Math.max(-0.15, Math.min(1.49, drag.pitch + dy * 0.0065))
        camRef.current = { yaw: nextYaw, pitch: nextPitch, zoom: camRef.current.zoom }
        setViewName('custom')
        drawNow()
      }, [drawNow])

      const onPointerUp = useCallback((event) => {
        if (event.isPrimary === false) return
        dragRef.current = null
        try { event.currentTarget.releasePointerCapture(event.pointerId) } catch { /* ignore */ }
      }, [])

      const resetView = useCallback(() => { applyView('three') }, [applyView])

      const nowTurns = traj ? seriesAt(traj, 'turnSeries', time) : 0
      const nowBottom = traj ? seriesAt(traj, 'bottomSeries', time) : 0
      const poseNow = traj ? poseAt(traj, time) : 0
      const speedButtons = [1, 4, 12, 30]
      const failNote = traj && phase === 'ready' && !passed
        ? (traj.warning ? t('failNoteWarning') : (hitTime !== null && hitTime !== undefined ? fmt(t('failNoteHit'), { t: hitTime.toFixed(2) }) : t('failNoteUntouched')))
        : ''

      return h('section', { className: 'psx-card psx-replay-card', ref: props.sectionRef, 'data-pen-spin': 'replay', 'aria-label': t('replayHeading') },
        h('div', { className: 'psx-replay-head' },
          h('h3', { className: 'psx-card-title' }, t('replayHeading')),
        ),
        h('div', { className: 'psx-canvas-wrap', ref: wrapRef, 'data-pen-spin': 'canvas-wrap' },
          h('canvas', {
            className: 'psx-canvas', ref: canvasRef, role: 'img',
            'aria-label': fmt(t('canvasAria'), { seed, result: passed ? t('pass') : t('fail'), turns: traj ? traj.turns.toFixed(2) : '…' }),
            'data-pen-spin': 'canvas',
            onPointerDown: onPointerDown, onPointerMove: onPointerMove, onPointerUp: onPointerUp, onPointerCancel: onPointerUp,
            onDoubleClick: resetView,
          }),
          phase === 'ready'
            ? h('div', { className: 'psx-canvas-hud', 'aria-hidden': 'true' },
              h('span', { className: 'psx-hud-left' },
                h('span', { className: 'psx-hud-chip ' + (passed ? 'is-pass' : 'is-fail') }, (passed ? t('pass') : t('fail')) + ' · ' + fmt(t('seedTag'), { seed })),
                hand !== 'nominal' && props.handLabel
                  ? h('span', { className: 'psx-hud-chip is-hand', 'data-pen-spin': 'hand-chip' }, props.handLabel)
                  : null,
              ),
            )
            : null,
          phase === 'idle'
            ? h('div', { className: 'psx-canvas-overlay', 'data-pen-spin': 'replay-idle', role: 'status' },
              h('span', null, t('replayIdle')),
            )
            : null,
          phase === 'loading'
            ? h('div', { className: 'psx-canvas-overlay', 'data-pen-spin': 'replay-loading', role: 'status' },
              h('span', { className: 'psx-spinner', 'aria-hidden': 'true' }),
              h('span', null, t('replayLoading')),
              h('span', { className: 'psx-progress', 'aria-hidden': 'true' }),
            )
            : null,
          phase === 'error'
            ? h('div', { className: 'psx-canvas-overlay is-error', 'data-pen-spin': 'replay-error', role: 'alert' },
              h('span', { className: 'psx-overlay-error' }, t('replayError') + (locale === 'en' ? ': ' : '：') + error),
              h('button', { type: 'button', className: 'psx-btn', onClick: () => setRetryTick((n) => n + 1) }, t('retry')),
            )
            : null,
          phase === 'ready' && ended
            ? h('div', { className: 'psx-end-overlay', 'data-pen-spin': 'end-overlay' },
              h('div', { className: 'psx-end-card', role: 'group', 'aria-label': t('endTitle') },
                h('span', { className: 'psx-end-title', 'data-pen-spin': 'end-title' }, t('endTitle')),
                h('div', { className: 'psx-end-actions' },
                  h('button', {
                    type: 'button', className: 'psx-btn psx-end-btn', 'data-pen-spin': 'end-prev',
                    disabled: props.prevSeed === null || props.prevSeed === undefined,
                    onClick: () => { if (props.prevSeed !== null && props.prevSeed !== undefined && props.onStep) props.onStep(props.prevSeed) },
                  }, h(StepGlyph, { dir: 'prev' }), t('prevSeed')),
                  h('button', {
                    type: 'button', className: 'psx-btn is-primary psx-end-btn', 'data-pen-spin': 'end-replay',
                    onClick: restart,
                  }, h(ReplayGlyph), t('replay')),
                  h('button', {
                    type: 'button', className: 'psx-btn psx-end-btn', 'data-pen-spin': 'end-next',
                    disabled: props.nextSeed === null || props.nextSeed === undefined,
                    onClick: () => { if (props.nextSeed !== null && props.nextSeed !== undefined && props.onStep) props.onStep(props.nextSeed) },
                  }, t('nextSeed'), h(StepGlyph, { dir: 'next' })),
                ),
              ),
            )
            : null,
        ),
        h('div', { className: 'psx-transport' },
          h('button', {
            type: 'button', className: 'psx-btn is-primary', onClick: togglePlay, disabled: phase !== 'ready',
            'data-pen-spin': 'play', 'aria-label': playing ? t('pause') : (time >= end - 0.01 && time > 0 ? t('replay') : t('play')),
          }, h(PlayGlyph, { playing }), playing ? t('pause') : (time >= end - 0.01 && time > 0 ? t('replay') : t('play'))),
          h('button', {
            type: 'button', className: 'psx-btn psx-btn-icon', onClick: restart, disabled: phase !== 'ready',
            'data-pen-spin': 'restart', 'aria-label': t('replay'), title: t('replay'),
          }, h(ReplayGlyph)),
          h('input', {
            className: 'psx-scrub', type: 'range', min: start, max: Math.max(start + 0.1, end), step: 0.05, value: Math.min(Math.max(time, start), end),
            onChange: (event) => scrubTo(event.target.value),
            'aria-label': t('scrubLabel'), disabled: phase !== 'ready',
            'data-pen-spin': 'scrub',
          }),
          h('span', { className: 'psx-time', 'data-pen-spin': 'time' }, fmt(t('timeLabel'), { t: time.toFixed(1), end: end.toFixed(1) })),
        ),
        h('div', { className: 'psx-row' },
          h('span', { className: 'psx-row-label' }, t('speedLabel')),
          h('div', { className: 'psx-seg', role: 'group', 'aria-label': t('speedLabel') },
            speedButtons.map((value) => h('button', {
              key: value, type: 'button', className: 'psx-seg-btn', 'aria-pressed': speed === value,
              onClick: () => setSpeed(value), 'data-pen-spin': 'speed-' + value,
            }, value + '×')),
          ),
          h('span', { className: 'psx-row-label', style: { marginLeft: '2px' } }, t('viewLabel')),
          h('div', { className: 'psx-seg', role: 'group', 'aria-label': t('viewLabel') },
            [['three', t('view3d')], ['top', t('viewTop')], ['side', t('viewSide')]].map(([name, label]) => h('button', {
              key: name, type: 'button', className: 'psx-seg-btn', 'aria-pressed': viewName === name,
              onClick: () => applyView(name), 'data-pen-spin': 'view-' + name,
            }, label)),
            h('button', { type: 'button', className: 'psx-seg-btn', onClick: () => zoomBy(1.22), 'aria-label': t('zoomIn'), title: t('zoomIn'), 'data-pen-spin': 'zoom-in' }, '+'),
            h('button', { type: 'button', className: 'psx-seg-btn', onClick: () => zoomBy(0.82), 'aria-label': t('zoomOut'), title: t('zoomOut'), 'data-pen-spin': 'zoom-out' }, '−'),
            h('button', { type: 'button', className: 'psx-seg-btn', onClick: resetView, 'data-pen-spin': 'view-reset', title: t('viewReset') }, t('viewReset')),
          ),
        ),
        phase === 'ready' && traj
          ? h('div', { className: 'psx-metrics', 'data-pen-spin': 'metrics' },
            h('div', { className: 'psx-metric' },
              h('span', { className: 'psx-metric-k' }, t('turnsNow')),
              h('span', { className: 'psx-metric-v' }, nowTurns.toFixed(2) + '  ', h('span', { className: 'psx-muted' }, fmt(t('turnsFinal'), { turns: traj.turns.toFixed(2) }))),
            ),
            h('div', { className: 'psx-metric' },
              h('span', { className: 'psx-metric-k' }, t('touchedLabel')),
              h('span', { className: 'psx-metric-v ' + (touched ? 'is-ok' : 'is-bad') }, touched ? (touchTime !== null && touchTime !== undefined ? fmt(t('touchedAt'), { t: touchTime.toFixed(2) }) : t('touchedLabel')) : t('touchedNever')),
            ),
            h('div', { className: 'psx-metric' },
              h('span', { className: 'psx-metric-k' }, t('hitLabel')),
              h('span', { className: 'psx-metric-v ' + (hitTime !== null && hitTime !== undefined ? 'is-bad' : 'is-ok') }, hitTime !== null && hitTime !== undefined ? fmt(t('hitAt'), { t: hitTime.toFixed(2) }) : t('noHit')),
            ),
            h('div', { className: 'psx-metric' },
              h('span', { className: 'psx-metric-k' }, t('poseLabel')),
              h('span', { className: 'psx-metric-v' }, fmt(t('poseValue'), { start: traj.startPose + 1, now: poseNow + 1 })),
            ),
            h('div', { className: 'psx-metric' },
              h('span', { className: 'psx-metric-k' }, t('clearanceLabel')),
              h('span', { className: 'psx-metric-v ' + (nowBottom > 0 ? '' : 'is-bad') }, fmt(t('clearanceValue'), { v: Math.max(0, nowBottom).toFixed(3) }) + ' ', h('span', { className: 'psx-muted' }, t('clearanceNote'))),
            ),
          )
          : null,
        failNote ? h('div', { className: 'psx-failnote', role: 'note', 'data-pen-spin': 'fail-note' }, failNote) : null,
        h('details', { className: 'psx-details psx-replay-help', 'data-pen-spin': 'replay-help' },
          h('summary', null, t('replayHelpSummary')),
          h('p', { className: 'psx-pose-note' }, t('poseNote')),
          h('p', { className: 'psx-pose-note' }, t('replayHint')),
        ),
        props.children || null,
      )
    }

    /* ------------------------------------------------------------------ *
     * SeedGrid — 128 cells for the currently selected pen x hand group
     * ------------------------------------------------------------------ */

    const SeedGrid = React.memo(function SeedGrid(props) {
      const t = props.t
      const selectedSeed = props.selectedSeed
      const results = props.results || []
      const focusSeed = results.some((r) => r.seed === selectedSeed) ? selectedSeed : (results.length ? results[0].seed : null)
      const onCellKeyDown = (event, index) => {
        const step = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : event.key === 'ArrowUp' ? -16 : event.key === 'ArrowDown' ? 16 : 0
        let next = -1
        if (event.key === 'Home') next = 0
        else if (event.key === 'End') next = results.length - 1
        else if (step !== 0) next = Math.max(0, Math.min(results.length - 1, index + step))
        else return
        event.preventDefault()
        const row = results[next]
        if (!row) return
        props.onSelect(row.seed)
        try {
          const grid = event.currentTarget.parentElement
          const target = grid ? grid.querySelector('[data-seed="' + row.seed + '"]') : null
          if (target && typeof target.focus === 'function') target.focus()
        } catch { /* ignore */ }
      }
      return h('div', { className: 'psx-grid-block', 'data-pen-spin': 'grid-block' },
        h('div', { className: 'psx-grid', role: 'group', 'aria-label': t('gridHeading'), 'data-pen-spin': 'seed-grid' },
          results.map((row, index) => h('button', {
            key: row.seed, type: 'button',
            className: 'psx-cell ' + (row.passed ? 'is-pass' : 'is-fail') + (row.seed === selectedSeed ? ' is-sel' : ''),
            title: 'seed ' + row.seed + ' · ' + (row.passed ? t('pass') : t('fail')) + ' · ' + row.turns.toFixed(2) + ' · ' + (row.hitTime !== null && row.hitTime !== undefined ? fmt(t('hitAt'), { t: row.hitTime.toFixed(2) }) : t('noHit')),
            'aria-label': fmt(t('gridCellAria'), { seed: row.seed, result: row.passed ? t('pass') : t('fail'), turns: row.turns.toFixed(2) }),
            'aria-pressed': row.seed === selectedSeed,
            tabIndex: row.seed === focusSeed ? 0 : -1,
            'data-seed': String(row.seed), 'data-passed': row.passed ? 'true' : 'false',
            onClick: () => props.onSelect(row.seed),
            onKeyDown: (event) => onCellKeyDown(event, index),
          })),
        ),
        h('div', { className: 'psx-grid-legend' },
          h('span', { className: 'psx-legend-item' }, h('span', { className: 'psx-swatch is-pass' }), t('filterPass')),
          h('span', { className: 'psx-legend-item' }, h('span', { className: 'psx-swatch is-fail' }), t('filterFail')),
          h('span', { className: 'psx-legend-item' }, h('span', { className: 'psx-swatch is-sel' }), t('selected')),
          h('span', { className: 'psx-grid-hint' }, t('gridHint')),
        ),
      )
    })

    /* ------------------------------------------------------------------ *
     * PenSpinPanel
     * ------------------------------------------------------------------ */

    function PenSpinPanel(props) {
      const t = useMemo(() => makeT(props || {}), [props && props.t, props && props.locale])
      const locale = currentLocale(props)
      const initial = props && props.__initial ? props.__initial : null
      const initialVersion = versionOf(initial || {})
      const storedSelection = initial ? null : readStoredSelection()
      const [state, setState] = useState(() => initial
        ? { phase: 'ready', summary: initial.summary || null, robustness: initial.robustness || null, runtime: initial.runtime || {}, error: '' }
        : { phase: 'loading', summary: null, robustness: null, runtime: null, error: '' })
      const [policyId, setPolicyId] = useState(() => (storedSelection && storedSelection.policyId) || (initial && initial.policyId) || 'base')
      const [seed, setSeed] = useState(() => (storedSelection && storedSelection.seed) || (initial && initial.seed) || 845230)
      const [hand, setHand] = useState(() => (storedSelection && storedSelection.hand) || (initial && initial.hand) || 'nominal')
      const aliveRef = useRef(true)
      const replayRef = useRef(null)
      const [loadTick, setLoadTick] = useState(0)
      const [restartTick, setRestartTick] = useState(0)
      const [dataTick, setDataTick] = useState(0)
      const [syncAt, setSyncAt] = useState(0)
      const unmountedRef = useRef(false)
      const loadedDataRevRef = useRef(initialVersion.dataRev)
      const loadedUiRevRef = useRef(initialVersion.uiRev)
      const loadedHostRevRef = useRef(initialVersion.hostRev)
      const loadedSimRevRef = useRef(initialVersion.simRev)
      const uiTimerRef = useRef(0)
      const reloadingRef = useRef(false)

      /* Auto-refresh: data is re-fetched in place; a changed client bundle is
         swapped by DSH HMR (or by the module system / page reload fallback);
         a changed Host half reloads the page; a changed simulation runtime
         re-fetches the current trajectory. */
      const reloadPage = () => {
        if (reloadingRef.current || unmountedRef.current) return
        reloadingRef.current = true
        try {
          if (typeof window !== 'undefined' && window.location && typeof window.location.reload === 'function') window.location.reload()
        } catch { /* ignore */ }
      }

      const scheduleUiRefresh = (nextMeta) => {
        if (unmountedRef.current || uiTimerRef.current) return
        const targetRev = nextMeta.uiRev && nextMeta.uiRev !== loadedUiRevRef.current ? nextMeta.uiRev : ''
        const targetHost = nextMeta.hostRev && nextMeta.hostRev !== loadedHostRevRef.current ? nextMeta.hostRev : ''
        if (!targetRev && !targetHost) return
        uiTimerRef.current = setTimeout(() => {
          uiTimerRef.current = 0
          if (unmountedRef.current || reloadingRef.current) return
          if (typeof document !== 'undefined' && document.visibilityState === 'hidden') { scheduleUiRefresh(nextMeta); return }
          // Host-half code changed: a page reload is needed to pick up new routes.
          if (targetHost) { reloadPage(); return }
          // Client-only change: DSH HMR normally swaps the plugin within ~500 ms.
          // If this (old) component is still mounted after the grace period, ask
          // the module system to replace the entry with the rebuilt bundle.
          const mods = clientModulesService()
          const entries = mods && mods.entries
          if (targetRev && nextMeta.uiReloadable && entries && typeof entries.reload === 'function') {
            let settled = false
            try {
              Promise.resolve(entries.reload('pen-spin', targetRev)).then(() => {
                if (settled) return
                settled = true
                setTimeout(() => { if (!unmountedRef.current && !reloadingRef.current) reloadPage() }, 900)
              }).catch(() => { if (!settled) { settled = true; reloadPage() } })
              return
            } catch { /* fall through to a page reload */ }
          }
          reloadPage()
        }, 1000)
      }

      const applySimUpdate = (nextMeta) => {
        if (nextMeta.simRev && nextMeta.simRev !== loadedSimRevRef.current) {
          loadedSimRevRef.current = nextMeta.simRev
          TRAJ_CACHE.clear()
          setDataTick((n) => n + 1)
          return true
        }
        return false
      }

      const applyDataUpdate = async (nextMeta) => {
        try {
          const body = await apiJson('/state')
          if (!body || !body.summary || unmountedRef.current) return
          const v = versionOf(body)
          loadedDataRevRef.current = v.dataRev || nextMeta.dataRev || loadedDataRevRef.current
          applySimUpdate(v)
          if (v.simRev) loadedSimRevRef.current = v.simRev
          setState({ phase: 'ready', summary: body.summary, robustness: body.robustness || null, runtime: body.runtime || {}, error: '' })
          setSyncAt(Date.now())
          const uiChanged = v.uiRev && v.uiRev !== loadedUiRevRef.current
          const hostChanged = v.hostRev && v.hostRev !== loadedHostRevRef.current
          if (uiChanged || hostChanged) scheduleUiRefresh(v)
        } catch { /* next poll retries */ }
      }

      useEffect(() => {
        if (initial) return undefined
        aliveRef.current = true
        setState((prev) => (prev.phase === 'ready' ? prev : { phase: 'loading', summary: null, robustness: null, runtime: null, error: '' }))
        apiJson('/state').then((body) => {
          if (!aliveRef.current) return
          if (!body || !body.summary) {
            setState({ phase: 'error', summary: null, robustness: null, runtime: body ? body.runtime : null, error: t('noSummary') })
            return
          }
          const v = versionOf(body)
          loadedDataRevRef.current = v.dataRev
          loadedUiRevRef.current = v.uiRev
          loadedHostRevRef.current = v.hostRev
          loadedSimRevRef.current = v.simRev
          setState({ phase: 'ready', summary: body.summary, robustness: body.robustness || null, runtime: body.runtime || {}, error: '' })
        }).catch((err) => {
          if (!aliveRef.current) return
          setState({ phase: 'error', summary: null, robustness: null, runtime: null, error: err && err.message ? err.message : String(err) })
        })
        return () => { aliveRef.current = false }
      }, [loadTick, initial])

      useEffect(() => {
        unmountedRef.current = false
        return () => {
          unmountedRef.current = true
          if (uiTimerRef.current) { clearTimeout(uiTimerRef.current); uiTimerRef.current = 0 }
        }
      }, [])

      useEffect(() => {
        if (initial) return
        storeSelection({ policyId, seed, hand })
      }, [initial, policyId, seed, hand])

      /* Version poll (about every 1.5 s while the page is visible).  The probe
         is a tiny conditional GET: unchanged answers only `{ok, unchanged}`. */
      useEffect(() => {
        if (initial || typeof document === 'undefined') return undefined
        if (state.phase !== 'ready') return undefined
        let stopped = false
        let timer = 0
        let failures = 0
        let checking = false
        const schedule = (ms) => { if (!stopped) timer = setTimeout(run, ms) }
        const run = async () => {
          if (stopped || checking) return
          checking = true
          try {
            if (typeof document.visibilityState === 'string' && document.visibilityState === 'hidden') { checking = false; schedule(2500); return }
            const query = '/version?dataRev=' + encodeURIComponent(loadedDataRevRef.current)
              + '&uiRev=' + encodeURIComponent(loadedUiRevRef.current)
              + '&hostRev=' + encodeURIComponent(loadedHostRevRef.current)
              + '&simRev=' + encodeURIComponent(loadedSimRevRef.current)
            const body = await apiJson(query)
            checking = false
            failures = 0
            if (body && body.ok && body.unchanged !== true) {
              const next = versionOf(body)
              applySimUpdate(next)
              if (next.dataRev && next.dataRev !== loadedDataRevRef.current) await applyDataUpdate(next)
              const uiChanged = Boolean(next.uiRev) && next.uiRev !== loadedUiRevRef.current
              const hostChanged = Boolean(next.hostRev) && next.hostRev !== loadedHostRevRef.current
              if (uiChanged || hostChanged) scheduleUiRefresh(next)
            }
            schedule(1500)
          } catch (err) {
            checking = false
            failures += 1
            schedule(Math.min(8000, 1500 + failures * 1000))
          }
        }
        const onVisibility = () => {
          if (stopped) return
          if (typeof document.visibilityState !== 'string' || document.visibilityState === 'visible') {
            if (timer) clearTimeout(timer)
            run()
          }
        }
        document.addEventListener('visibilitychange', onVisibility)
        schedule(1200)
        return () => {
          stopped = true
          if (timer) clearTimeout(timer)
          document.removeEventListener('visibilitychange', onVisibility)
        }
      }, [initial, state.phase])

      const summary = state.summary
      const policies = summary && Array.isArray(summary.policies) ? summary.policies : []
      const policy = useMemo(() => {
        if (!policies.length) return null
        return policies.find((p) => p.id === policyId) || policies[0]
      }, [policies, policyId])
      const robustness = state.robustness || null
      const firstSeedFor = useCallback((handId, configId) => {
        const cfg = configId || policyId
        if (handId === 'nominal') {
          const p = policies.find((x) => x.id === cfg)
          const rows = p && Array.isArray(p.results) ? p.results : []
          return rows.length ? rows[0].seed : null
        }
        const hands = robustness && Array.isArray(robustness.hands) ? robustness.hands : []
        const h = hands.find((x) => x.id === handId)
        const rows = h && h.results && h.results[cfg] && h.results[cfg].results
        return rows && rows.length ? rows[0].seed : null
      }, [robustness, policies, policyId])
      useEffect(() => {
        // Wait for the first data load: a persisted/HMR-restored random hand
        // must not be reset to nominal while robustness is still null.
        if (state.phase !== 'ready' || hand === 'nominal') return
        const hands = robustness && Array.isArray(robustness.hands) ? robustness.hands : []
        if (!hands.some((h) => h.id === hand)) setHand('nominal')
      }, [hand, robustness, state.phase])

      useEffect(() => {
        if (!summary) return
        const range = summary.scene && summary.scene.seeds
        if (range) {
          const start = range.start
          const count = range.count
          if (!(seed >= start && seed < start + count)) setSeed(start)
        }
        if (policy && policy.id !== policyId) setPolicyId(policy.id)
      }, [summary, policy, policyId, seed])

      const matrixHands = useMemo(() => {
        const list = [{ id: 'nominal', label: t('handNominal'), title: t('handNominalTitle') }]
        const hs = robustness && Array.isArray(robustness.hands) ? robustness.hands : []
        for (const h of hs) {
          const n = String(h.id).replace('hand-', '')
          list.push({ id: h.id, label: t('handRandomShort') + ' #' + n, title: 'hand seed ' + (h.handSeed !== undefined ? h.handSeed : '') })
        }
        return list
      }, [robustness, t])
      const cellStats = useCallback((handId, configId) => {
        if (handId === 'nominal') {
          const p = policies.find((x) => x.id === configId)
          if (!p) return null
          const total = p.total || (p.results ? p.results.length : 0)
          const passed = p.passed || 0
          const hit = p.hitCount !== undefined ? p.hitCount : (p.results || []).filter((r) => !r.passed && r.hitTime !== null && r.hitTime !== undefined).length
          return { passed, total, rate: total ? passed / total : 0, meanTurns: p.meanTurns, meanTurnsPassed: p.meanTurnsPassed, fails: Math.max(0, total - passed), hitCount: hit }
        }
        const hs = robustness && Array.isArray(robustness.hands) ? robustness.hands : []
        const h = hs.find((x) => x.id === handId)
        const r = h && h.results && h.results[configId]
        if (!r) return null
        return {
          passed: r.passed || 0, total: r.total || 0, rate: r.total ? r.passed / r.total : 0,
          meanTurns: r.meanTurns, meanTurnsPassed: r.meanTurnsPassed,
          fails: Math.max(0, (r.total || 0) - (r.passed || 0)), hitCount: r.hitCount || 0,
        }
      }, [policies, robustness])
      const colParts = useCallback((p) => {
        const sl = pickLabel(p.shortLabel, locale)
        const idx = sl.indexOf(' · ')
        return { top: idx >= 0 ? sl.slice(0, idx) : sl, rest: idx >= 0 ? sl.slice(idx + 3) : '', full: sl, script: p.script || '' }
      }, [locale])

      const scrollToReplay = useCallback(() => {
        try {
          const el = replayRef.current
          if (el && typeof el.scrollIntoView === 'function') {
            let smooth = true
            try { smooth = !(typeof window !== 'undefined' && window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) } catch { smooth = true }
            el.scrollIntoView({ block: 'start', behavior: smooth ? 'smooth' : 'auto' })
          }
        } catch { /* scroll is best-effort */ }
      }, [])
      // The 128-cell grid shows the selected pen x hand group, so a cell click
      // only changes the seed (hand + pen stay) and brings the replay into view.
      const selectSeed = useCallback((next) => {
        if (next === seed) setRestartTick((n) => n + 1)
        else setSeed(next)
        scrollToReplay()
      }, [scrollToReplay, seed])
      // Picking a matrix cell (or a row/column header) selects that pen x hand
      // group and starts from its FIRST seed (no scroll jump, so the matrix card
      // stays where it is).  Clicking the current group again restarts from the
      // first seed.
      const pickHand = useCallback((handId, configId) => {
        const cfg = configId || policyId
        const same = handId === hand && cfg === policyId
        const next = firstSeedFor(handId, cfg)
        if (cfg !== policyId) setPolicyId(cfg)
        setHand(handId)
        if (next !== null && next !== undefined) {
          if (same && next === seed) setRestartTick((n) => n + 1)
          else setSeed(next)
        }
      }, [firstSeedFor, policyId, hand, seed])
      const handLabel = (matrixHands.find((x) => x.id === hand) || {}).label || hand
      const head = h('header', { className: 'psx-head' },
        h('div', { className: 'psx-title-row' },
          h('span', { className: 'psx-logo' }, h(PenGlyph, { size: 15 })),
          h('h2', { className: 'psx-title' }, t('title')),
          h('span', { className: 'psx-badge psx-badge-accent' }, t('badgeCpu')),
          h('span', { className: 'psx-badge' }, t('badgeBytes')),
        ),
        h('p', { className: 'psx-sub' }, t('subtitle')),
      )

      if (state.phase === 'loading') {
        return h('div', { className: 'psx-root', 'data-pen-spin': 'panel', 'aria-label': t('panelAria') },
          h('style', null, CSS),
          head,
          h('div', { className: 'psx-empty', role: 'status', 'data-pen-spin': 'panel-loading' },
            h('span', { className: 'psx-spinner', style: { display: 'inline-block', marginBottom: '6px' }, 'aria-hidden': 'true' }),
            h('div', null, t('loading')),
          ),
        )
      }
      if (state.phase === 'error' || !policy) {
        return h('div', { className: 'psx-root', 'data-pen-spin': 'panel', 'aria-label': t('panelAria') },
          h('style', null, CSS),
          head,
          h('div', { className: 'psx-error-box', role: 'alert', 'data-pen-spin': 'panel-error' },
            h('strong', null, t('loadError')),
            h('span', null, state.error || t('noSummary')),
            h('button', { type: 'button', className: 'psx-btn', onClick: () => setLoadTick((n) => n + 1) }, t('retry')),
          ),
        )
      }

      const curStats = cellStats(hand, policyId) || cellStats('nominal', policyId)
      const curRate = curStats ? curStats.rate : 0
      const curPassed = curStats ? curStats.passed : 0
      const curTotal = curStats ? curStats.total : 0
      const curFails = curStats ? curStats.fails : 0
      const curHit = curStats ? curStats.hitCount : 0
      const curMeanPass = curStats && curStats.meanTurnsPassed !== undefined ? Number(curStats.meanTurnsPassed).toFixed(2) : '—'
      const curMeanAll = curStats && curStats.meanTurns !== undefined ? Number(curStats.meanTurns).toFixed(2) : '—'
      const curLabel = pickLabel(policy.shortLabel, locale) + ' × ' + handLabel
      // The 128-cell grid follows the matrix selection: nominal -> summary.json,
      // random hand -> that hand's per-seed results for the selected pen.
      const gridResults = (() => {
        if (hand === 'nominal') return policy.results || []
        const hs = robustness && Array.isArray(robustness.hands) ? robustness.hands : []
        const h = hs.find((x) => x.id === hand)
        const r = h && h.results ? h.results[policyId] : null
        return r && Array.isArray(r.results) && r.results.length ? r.results : (policy.results || [])
      })()
      const firstSeed = firstSeedIn(gridResults) || 845230
      const nextSeed = nextSeedIn(gridResults, seed)
      const prevSeed = prevSeedIn(gridResults, seed)
      // End-of-playback overlay: move to the previous / next seed in the same
      // pen x hand group (no scroll); the load effect plays it automatically.
      const stepSeed = (next) => { if (next !== null && next !== undefined) setSeed(next) }
      const playFromFirst = () => {
        if (seed === firstSeed) setRestartTick((n) => n + 1)
        else setSeed(firstSeed)
        scrollToReplay()
      }

      /* Matrix = 笔型 (rows) × 手型 (columns).  Each cell is a rate; the count
         lives in the summary line and in the cell's title/aria-label. */
      const matrixCol = (hnd) => {
        const sel = hnd.id === hand
        const isRandom = hnd.id !== 'nominal'
        return h('th', { key: hnd.id, scope: 'col' },
          h('button', {
            type: 'button', className: 'psx-mx-col' + (sel ? ' is-active' : ''),
            title: hnd.title + ' · ' + t('matrixPick'),
            'data-pen-spin': 'matrix-col', 'data-matrix-hand': hnd.id,
            onClick: () => pickHand(hnd.id, policyId),
          },
            h('span', { className: 'psx-mx-col-name' }, isRandom ? t('handRandomShort') : hnd.label),
            isRandom
              ? h('span', { className: 'psx-mx-col-id' }, '#' + String(hnd.id).replace('hand-', ''))
              : h('span', { className: 'psx-mx-col-id is-base' }, t('handBaseline')),
          ),
        )
      }
      const matrixRow = (p) => {
        const c = colParts(p)
        const sel = p.id === policyId
        const scriptShort = String(c.script || '').replace(/\.py$/, '')
        return h('th', { key: p.id, scope: 'row' },
          h('button', {
            type: 'button', className: 'psx-mx-row' + (sel ? ' is-active' : ''),
            title: c.full + ' · ' + c.script + ' · ' + t('matrixPick'),
            'aria-label': c.full + ' · ' + c.script,
            'data-pen-spin': 'matrix-row', 'data-matrix-config': p.id,
            onClick: () => pickHand(hand, p.id),
          },
            h('span', { className: 'psx-mx-row-top' }, c.top),
            h('span', { className: 'psx-mx-row-mid' }, c.rest),
            h('span', { className: 'psx-mx-row-sub' }, scriptShort),
          ),
        )
      }
      const matrixCell = (p, hnd) => {
        const st = cellStats(hnd.id, p.id)
        const r = st ? st.rate : 0
        const cls = r >= 0.5 ? ' is-high' : r > 0 ? ' is-some' : ' is-zero'
        const sel = hnd.id === hand && p.id === policyId
        const rateText = st ? (r * 100).toFixed(1) + '%' : '—'
        const countText = st ? st.passed + '/' + st.total : '—'
        const penLabel = pickLabel(p.shortLabel, locale)
        return h('td', { key: hnd.id + ':' + p.id },
          h('button', {
            type: 'button', className: 'psx-mx-cell' + cls + (sel ? ' is-sel' : ''),
            'aria-pressed': sel,
            'aria-label': fmt(t('matrixAria'), { pen: penLabel, hand: hnd.label, passed: st ? st.passed : 0, total: st ? st.total : 0, rate: rateText }),
            title: penLabel + ' × ' + hnd.label + ' · ' + countText + ' (' + rateText + ') · ' + t('matrixPick'),
            'data-pen-spin': 'matrix-cell', 'data-matrix-hand': hnd.id, 'data-matrix-config': p.id,
            onClick: () => pickHand(hnd.id, p.id),
          },
            h('span', { className: 'psx-mx-rate' }, rateText),
          ),
        )
      }

      return h('div', { className: 'psx-root', 'data-pen-spin': 'panel', 'aria-label': t('panelAria') },
        h('style', null, CSS),
        head,
        /* 1 — overview + selection: 3 pen setups x 6 hands */
        h('section', { className: 'psx-card psx-matrix-card', 'data-pen-spin': 'matrix-card', 'aria-label': t('matrixHeading') },
          h('div', { className: 'psx-card-head' },
            h('h3', { className: 'psx-card-title' }, t('matrixHeading')),
            h('span', { className: 'psx-card-note' }, t('matrixSub')),
          ),
          h('div', { className: 'psx-matrix-wrap' },
            h('table', { className: 'psx-mx-table', 'data-pen-spin': 'matrix' },
              h('colgroup', null,
                h('col', { className: 'psx-mx-col-label' }),
                matrixHands.map((hnd) => h('col', { key: hnd.id })),
              ),
              h('thead', null, h('tr', null,
                h('th', { className: 'psx-mx-corner', scope: 'col' }, t('matrixCorner')),
                matrixHands.map(matrixCol),
              )),
              h('tbody', null, policies.map((p) => h('tr', { key: p.id }, matrixRow(p), matrixHands.map((hnd) => matrixCell(p, hnd))))),
            ),
          ),
          h('div', { className: 'psx-matrix-current', 'data-pen-spin': 'matrix-current' }, t('matrixCurrent'), h('strong', null, curLabel)),
          h('div', { className: 'psx-summary-strip' },
            h('span', { className: 'psx-summary-item' }, t('statPass') + ' ', h('strong', { className: curRate >= 0.5 ? 'is-ok' : '', 'data-pen-spin': 'stat-rate' }, (curRate * 100).toFixed(1) + '%'), ' ', h('span', { className: 'psx-muted' }, fmt(t('statPassSub'), { passed: curPassed, total: curTotal }))),
            h('span', { className: 'psx-summary-sep', 'aria-hidden': 'true' }, '·'),
            h('span', { className: 'psx-summary-item' }, t('statTurns') + ' ', h('strong', { 'data-pen-spin': 'stat-turns' }, curMeanPass), ' ', h('span', { className: 'psx-muted' }, fmt(t('statTurnsSub'), { mean: curMeanAll }))),
            h('span', { className: 'psx-summary-sep', 'aria-hidden': 'true' }, '·'),
            h('span', { className: 'psx-summary-item' }, t('statFail') + ' ', h('strong', { className: curFails ? 'is-bad' : 'is-ok', 'data-pen-spin': 'stat-fails' }, String(curFails)), ' ', h('span', { className: 'psx-muted' }, fmt(t('statFailSub'), { hit: curHit }))),
          ),
          h('p', { className: 'psx-card-note psx-matrix-hint', 'data-pen-spin': 'matrix-hint' }, t('matrixHint')),
        ),
        /* 2 — the replay card also hosts the 128-drop grid for the selected group */
        h(TrajectoryView, {
          policy, seed, hand, handLabel, t, locale, sectionRef: replayRef,
          prevSeed, nextSeed, onStep: stepSeed, restartTick, reloadTick: dataTick,
          __ended: Boolean(initial && initial.ended),
          __traj: props && props.__traj ? props.__traj : undefined,
        },
          h('div', { className: 'psx-grid-section', 'data-pen-spin': 'grid-section' },
            h('div', { className: 'psx-grid-head' },
              h('div', { className: 'psx-grid-head-left' },
                h('h4', { className: 'psx-section-title' }, t('gridHeading')),
                h('span', { className: 'psx-grid-combo', 'data-pen-spin': 'grid-combo' }, curLabel),
              ),
              h('button', {
                type: 'button', className: 'psx-btn psx-btn-sm', 'data-pen-spin': 'play-from-first',
                title: t('playFromFirstTitle'), onClick: playFromFirst,
              }, h(PlayGlyph, { playing: false }), t('playFromFirst')),
            ),
            h(SeedGrid, { results: gridResults, selectedSeed: seed, onSelect: selectSeed, t }),
          ),
        ),
        h('footer', { className: 'psx-footer' },
          h('span', null, t('footerSource')),
          h('span', null, fmt(t('generatedAt'), { at: formatStamp(summary.generatedAt || '') })),
          h('span', { className: 'psx-sync', 'data-pen-spin': 'sync-status', 'data-sync-at': syncAt ? String(syncAt) : '' },
            syncAt ? fmt(t('autoRefreshedAt'), { at: new Date(syncAt).toTimeString().slice(0, 5) }) : t('autoSync')),
        ),
      )
    }

    function PenSpinTitle(props) {
      const t = makeT(props || {})
      return h('span', { className: 'psx-chip' }, t('tabTitle'))
    }

    /* ------------------------------------------------------------------ *
     * Locale-aware tab / guide text (registration has no props)
     * ------------------------------------------------------------------ */

    function uiIsEnglish() {
      try {
        const lang = String((typeof document !== 'undefined' && document.documentElement && document.documentElement.getAttribute('lang')) || (typeof navigator !== 'undefined' && navigator.language) || 'zh')
        return lang.toLowerCase().startsWith('en')
      } catch {
        return false
      }
    }

    function tabTitle() { return uiIsEnglish() ? en.tabTitle : zh.tabTitle }
    function tabGuideDesc() { return uiIsEnglish() ? en.tabGuideDesc : zh.tabGuideDesc }

    /* ------------------------------------------------------------------ *
     * Registration
     * ------------------------------------------------------------------ */

    function apply(ctx) {
      try {
        if (ctx.locale && typeof ctx.locale.register === 'function') {
          ctx.effect(function () { return ctx.locale.register(NS, { zh: zh, en: en }) }, 'pen-spin: dictionaries')
        }
      } catch { /* locale is optional */ }
      let tabs = null
      try { tabs = ctx.sidebarRightTabs !== undefined ? ctx.sidebarRightTabs : (typeof ctx.get === 'function' ? ctx.get('sidebarRightTabs') : undefined) } catch { tabs = null }
      if (tabs === null || tabs === undefined || typeof tabs.register !== 'function') return false
      activeClientCtx = ctx
      try {
        ctx.effect(function () {
          return function () { if (activeClientCtx === ctx) activeClientCtx = null }
        }, 'pen-spin: update channel')
      } catch { /* ignore */ }
      try {
        ctx.effect(function () {
          return tabs.register({
            id: TAB_ID,
            kind: TAB_KIND,
            multiple: false,
            keepMounted: true,
            priority: 'extension',
            title: function () { return tabTitle() },
            guide: [{
              id: 'pen-spin',
              order: 27,
              title: function () { return tabTitle() },
              description: function () { return tabGuideDesc() },
              icon: PenGlyph,
            }],
          })
        }, 'pen-spin: tab type')
        ctx.effect(function () {
          return ctx.slots.inject('sidebar.right.pane.tab', function () {
            return ctx.slots.register({ name: 'sidebar.right.pane.tab', key: TAB_ID, locale: NS }, PenSpinPanel)
          })
        }, 'pen-spin: panel body')
        ctx.effect(function () {
          return ctx.slots.inject('sidebar.right.pane.tab.title', function () {
            return ctx.slots.register({ name: 'sidebar.right.pane.tab.title', key: TAB_ID, locale: NS }, PenSpinTitle)
          })
        }, 'pen-spin: panel title')
        // First-run convenience: open the tab once per browser profile so the
        // user sees the page immediately after installing the plugin.  Closing
        // it or reloading does not reopen it; later opens go through the guide
        // or the + control.
        try {
          const AUTO_KEY = 'pen-spin:auto-opened:v1'
          let opened = false
          try { opened = typeof localStorage !== 'undefined' && localStorage.getItem(AUTO_KEY) === '1' } catch { opened = false }
          if (!opened) {
            const service = ctx.sidebarRight || (typeof ctx.get === 'function' ? ctx.get('sidebarRight') : null)
            if (service && typeof service.openTab === 'function') {
              ctx.effect(function () {
                let retry = null
                const attempt = function () {
                  try {
                    service.openTab(TAB_KIND)
                    try { localStorage.setItem(AUTO_KEY, '1') } catch { /* ignore */ }
                    return true
                  } catch (error) {
                    try { if (typeof console !== 'undefined' && console.warn) console.warn('[pen-spin] auto-open attempt failed', error) } catch { /* ignore */ }
                    return false
                  }
                }
                const timer = setTimeout(function () {
                  if (!attempt()) retry = setTimeout(function () { attempt() }, 1500)
                }, 500)
                return function () {
                  clearTimeout(timer)
                  if (retry) clearTimeout(retry)
                }
              }, 'pen-spin: first-run open')
            }
          }
        } catch { /* auto-open is a convenience only */ }
        return true
      } catch (error) {
        try { if (typeof console !== 'undefined' && console.warn) console.warn('[pen-spin] register failed', error) } catch { /* ignore */ }
        return false
      }
    }

    return {
      inject: ['slots', 'locale', 'sidebarRight', 'sidebarRightTabs'],
      apply: apply,
      __test: {
        zh: zh,
        en: en,
        NS: NS,
        TAB_ID: TAB_ID,
        TAB_KIND: TAB_KIND,
        fmt: fmt,
        versionOf: versionOf,
        readStoredSelection: readStoredSelection,
        currentLocale: currentLocale,
        playEndOf: playEndOf,
        clipStartOf: clipStartOf,
        firstSeedIn: firstSeedIn,
        nextSeedIn: nextSeedIn,
        prevSeedIn: prevSeedIn,
        formatStamp: formatStamp,
        HIT_TAIL_SECONDS: HIT_TAIL_SECONDS,
        poseAt: poseAt,
        seriesAt: seriesAt,
        decodeTrajectory: decodeTrajectory,
        sampleTrajectory: sampleTrajectory,
        axisFromQuat: axisFromQuat,
        makeCamera: makeCamera,
        projectPoint: projectPoint,
        seedCacheReset: function () { TRAJ_CACHE.clear() },
      },
    }
  },
})

