#!/usr/bin/env node
/**
 * Offline checks for the pen-spin plugin: summary invariants, the browser
 * module's pure helpers (decoding, sampling, camera projection, playback
 * end/pose rules), and the cached trajectories.
 *
 *   node test/run.mjs
 */
import { readFileSync, existsSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import vm from 'node:vm'

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..')
const failures = []
function check(name, condition, detail = '') {
  if (condition) return
  failures.push(name + (detail ? ': ' + detail : ''))
  console.error('FAIL', name, detail)
}
function eq(name, actual, expected) {
  check(name, JSON.stringify(actual) === JSON.stringify(expected), `got ${JSON.stringify(actual)} expected ${JSON.stringify(expected)}`)
}

/* ---------------- summary invariants ---------------- */
const summary = JSON.parse(readFileSync(join(ROOT, 'data/summary.json'), 'utf8'))
check('summary ok', summary.ok === true)
eq('3 policies', summary.policies.map((p) => p.id), ['base', 'thick-base', 'thick-adj'])
eq('128 seeds', summary.scene.seeds, { start: 845230, count: 128 })
const expectedPass = { base: 111, 'thick-base': 113, 'thick-adj': 118 }
for (const policy of summary.policies) {
  const seeds = policy.results.map((r) => r.seed)
  eq(policy.id + ' seed order', seeds[0], 845230)
  eq(policy.id + ' seed last', seeds[127], 845357)
  eq(policy.id + ' unique seeds', new Set(seeds).size, 128)
  const passed = policy.results.filter((r) => r.passed)
  eq(policy.id + ' passed count', policy.passed, expectedPass[policy.id])
  eq(policy.id + ' passed rows', passed.length, expectedPass[policy.id])
  eq(policy.id + ' total', policy.total, 128)
  check(policy.id + ' pass rows have no hit', passed.every((r) => r.hitTime === null))
  check(policy.id + ' pass rows have >= 10 turns', passed.every((r) => r.turns >= 10))
  check(policy.id + ' touched all', policy.results.every((r) => r.touched === true))
  check(policy.id + ' fails hit floor', policy.results.filter((r) => !r.passed).every((r) => r.hitTime !== null))
  eq(policy.id + ' bytes 365', policy.bytes, 365)
  check(policy.id + ' no imports in source', !/\b(import|open|exec|eval|__)\b/.test(policy.source))
  check(policy.id + ' 8 poses x 22', policy.poses.length === 8 && policy.poses.every((p) => p.length === 22))
  check(policy.id + ' startPose 0..7', policy.results.every((r) => r.startPose >= 0 && r.startPose <= 7))
}

/* ---------------- load client.js in a tiny browser shim ---------------- */
let loaded = null
const sandbox = {
  window: { __ModuleLoader__: { load(entry) { loaded = entry } } },
  atob: (s) => Buffer.from(s, 'base64').toString('binary'),
  console,
  Math,
  Float32Array,
  Uint8Array,
  Array,
  Object,
  JSON,
  Number,
  String,
  Boolean,
  Error,
  isNaN,
  setTimeout,
  clearTimeout,
  performance,
  requestAnimationFrame: () => 0,
  cancelAnimationFrame: () => {},
}
sandbox.globalThis = sandbox
vm.createContext(sandbox)
vm.runInContext(readFileSync(join(ROOT, 'client.js'), 'utf8'), sandbox, { filename: 'client.js' })
check('client module registered', loaded !== null && loaded.id === 'pen-spin')
const stubReact = {
  createElement: () => null,
  useState: () => [null, () => {}],
  useEffect: () => {},
  useRef: () => ({ current: null }),
  useCallback: (fn) => fn,
  useMemo: (fn) => fn(),
  memo: (component) => component,
}
const mod = loaded.factory((name) => {
  if (name === 'react') return stubReact
  throw new Error('unexpected require: ' + name)
})
check('apply exported', typeof mod.apply === 'function')
const T = mod.__test
eq('tab id', T.TAB_ID, 'pen-spin')

/* ---------------- pure helpers ---------------- */
eq('fmt', T.fmt('seed {seed} / {missing}', { seed: 7 }), 'seed 7 / {missing}')
eq('poseAt start', T.poseAt({ startPose: 6 }, 0), 6)
eq('poseAt 120ms', T.poseAt({ startPose: 6 }, 0.12), 7)
eq('poseAt wraps', T.poseAt({ startPose: 6 }, 0.96), 6)
eq('playEnd pass', T.playEndOf({ hitTime: null, warning: false, endTime: 60 }), 60)
eq('playEnd hit', T.playEndOf({ hitTime: 0.97, warning: false, endTime: 60 }), 1.37)
eq('clipStart short fail', T.clipStartOf({ hitTime: 0.97 }), 0)
eq('clipStart late fail', T.clipStartOf({ hitTime: 56.905 }), 55.305)
eq('clipStart pass', T.clipStartOf({ hitTime: null }), 0)
eq('formatStamp', T.formatStamp('2026-12-31T12:16:05+0800'), '2026-12-31 12:16')
eq('formatStamp empty', T.formatStamp(''), '')
eq('versionOf full', T.versionOf({ dataRev: 'd', uiRev: 'u', uiReloadable: true, hostRev: 'h', simRev: 's' }), { dataRev: 'd', uiRev: 'u', uiReloadable: true, hostRev: 'h', simRev: 's' })
eq('versionOf empty', T.versionOf(null), { dataRev: '', uiRev: '', uiReloadable: false, hostRev: '', simRev: '' })
eq('versionOf strict reloadable', T.versionOf({ uiReloadable: 'true' }).uiReloadable, false)
sandbox.localStorage = { store: {}, getItem(k) { return this.store[k] ?? null }, setItem(k, v) { this.store[k] = String(v) }, removeItem(k) { delete this.store[k] } }
sandbox.localStorage.setItem('pen-spin:selection:v1', JSON.stringify({ policyId: 'thick-adj', seed: 845301, hand: 'hand-1' }))
const storedSel = T.readStoredSelection()
check('readStoredSelection', storedSel && storedSel.policyId === 'thick-adj' && storedSel.seed === 845301 && storedSel.hand === 'hand-1', JSON.stringify(storedSel))
sandbox.localStorage.setItem('pen-spin:selection:v1', 'not json')
eq('readStoredSelection bad json', T.readStoredSelection(), null)
sandbox.localStorage.setItem('pen-spin:selection:v1', JSON.stringify({ policyId: 'base', seed: 'x', hand: 7, extra: true }))
eq('readStoredSelection filters fields', T.readStoredSelection(), { policyId: 'base' })
delete sandbox.localStorage
eq('playEnd warning', T.playEndOf({ hitTime: null, warning: true, endTime: 1.2 }), 1.2)

/* playlist order: first / previous / next seed inside a group (end-of-playback overlay) */
eq('playlist first seed', T.firstSeedIn(summary.policies[0].results), 845230)
eq('playlist next seed', T.nextSeedIn(summary.policies[0].results, 845230), 845231)
eq('playlist next seed last', T.nextSeedIn(summary.policies[0].results, 845357), null)
eq('playlist next seed unknown', T.nextSeedIn(summary.policies[0].results, 1), null)
eq('playlist prev seed', T.prevSeedIn(summary.policies[0].results, 845231), 845230)
eq('playlist prev seed first', T.prevSeedIn(summary.policies[0].results, 845230), null)
eq('playlist prev seed last', T.prevSeedIn(summary.policies[0].results, 845357), 845356)
eq('playlist prev seed unknown', T.prevSeedIn(summary.policies[0].results, 1), null)
eq('playlist prev empty', T.prevSeedIn([], 1), null)
eq('playlist empty', [T.firstSeedIn([]), T.nextSeedIn([], 1)], [null, null])
const robustData = JSON.parse(readFileSync(join(ROOT, 'data/robustness.json'), 'utf8'))
const h1Rows = robustData.hands.find((h) => h.id === 'hand-1').results.base.results
eq('hand-1 playlist first/next/last', [T.firstSeedIn(h1Rows), T.nextSeedIn(h1Rows, 845301), T.nextSeedIn(h1Rows, 845357)], [845230, 845302, null])
eq('hand-1 prev/next around the pass', [T.prevSeedIn(h1Rows, 845301), T.nextSeedIn(h1Rows, 845301)], [845300, 845302])
const h2Rows = robustData.hands.find((h) => h.id === 'hand-2').results.base.results
eq('hand-2 playlist has passes', [h2Rows.length, h2Rows.filter((r) => r.passed).length, T.nextSeedIn(h2Rows, 845356)], [128, 126, 845357])

const axisOut = [0, 0, 0]
T.axisFromQuat([1, 0, 0, 0], axisOut)
eq('axis identity', axisOut, [1, 0, 0])
T.axisFromQuat([Math.SQRT1_2, 0, 0, Math.SQRT1_2], axisOut)
check('axis rotated z->y', Math.abs(axisOut[1] - 1) < 1e-6)

/* ---------------- cached trajectories ---------------- */
const cacheDir = join(ROOT, '.runtime/cache')
const demo1 = join(cacheDir, 'traj-base-845230.json')
const demo2 = join(cacheDir, 'traj-base-845239.json')
check('demo trajectory 845230 exists', existsSync(demo1))
check('demo trajectory 845239 exists', existsSync(demo2))
if (existsSync(demo1) && existsSync(demo2)) {
  for (const file of [demo1, demo2]) {
    const raw = JSON.parse(readFileSync(file, 'utf8'))
    eq(file.split('/').pop() + ' 1501 frames', raw.frameCount, 1501)
    eq(file.split('/').pop() + ' stride', raw.frameStrideFloats, 76)
    eq(file.split('/').pop() + ' 23 hand bodies', raw.handBodyCount, 23)
    check(file.split('/').pop() + ' series lengths', raw.turnSeries.length === 1501 && raw.bottomSeries.length === 1501)
  }
  const rawPass = JSON.parse(readFileSync(demo1, 'utf8'))
  const traj = T.decodeTrajectory(rawPass)
  eq('decoded flat length', traj.flat.length, 1501 * 76)
  const sample = { bodies: new Float32Array(23 * 3), pen: new Float32Array(3), quat: new Float32Array(4) }
  T.sampleTrajectory(traj, 0, sample)
  check('pen start above 0.3m', sample.pen[2] > 0.3, 'z=' + sample.pen[2])
  check('quat unit', Math.abs(Math.hypot(...sample.quat) - 1) < 1e-4, 'norm=' + Math.hypot(...sample.quat))
  check('all hand bodies finite', Array.from(sample.bodies).every((v) => Number.isFinite(v)))
  T.sampleTrajectory(traj, 30, sample)
  check('pen at 30s near hand', sample.pen[2] > 0.03 && sample.pen[2] < 0.35, 'z=' + sample.pen[2])
  check('turn series at end', Math.abs(traj.turnSeries[1500] - rawPass.turns) < 0.01)
  check('turn series monotone-ish at 30s', T.seriesAt(traj, 'turnSeries', 30) > 10)
  const cam = T.makeCamera({ yaw: 0.56, pitch: 0.44, zoom: 1 }, sample.pen[2], 380 / 280, 280)
  const p0 = T.projectPoint([-0.07, 0, 0.1], cam, 380, 280)
  check('palm projects on screen', p0 && p0.x > 40 && p0.x < 340 && p0.y > 40 && p0.y < 240, JSON.stringify(p0))
  let onScreen = 0
  for (let i = 0; i < 23; i++) {
    const p = T.projectPoint([sample.bodies[i * 3], sample.bodies[i * 3 + 1], sample.bodies[i * 3 + 2]], cam, 380, 280)
    if (p && p.x >= 0 && p.x <= 380 && p.y >= 0 && p.y <= 280) onScreen++
  }
  check('most hand bodies on screen', onScreen >= 18, 'onScreen=' + onScreen)
  const rawFail = JSON.parse(readFileSync(demo2, 'utf8'))
  eq('fail hit time', rawFail.hitTime, 0.97)
  eq('fail play end', T.playEndOf(rawFail), 1.37)
  const trajFail = T.decodeTrajectory(rawFail)
  eq('fail turns frozen', Math.round(trajFail.turnSeries[trajFail.turnSeries.length - 1] * 100) / 100, Math.round(rawFail.turns * 100) / 100)
}

/* ---------------- client registration against a fake ctx ---------------- */
{
  const tabTypes = []
  const slotRegs = []
  const localeRegs = []
  const fakeCtx = {
    effect(fn) { return fn() },
    locale: { register(ns, table) { localeRegs.push({ ns, table }); return () => {} } },
    sidebarRightTabs: { register(definition) { tabTypes.push(definition); return () => {} } },
    slots: {
      inject(name, callback) { return callback() },
      register(descriptor, component) { slotRegs.push({ descriptor, component }); return () => {} },
    },
  }
  const ok = mod.apply(fakeCtx)
  check('apply ok', ok === true)
  eq('one tab type', tabTypes.length, 1)
  eq('tab id/kind', [tabTypes[0].id, tabTypes[0].kind], ['pen-spin', 'pen-spin'])
  eq('tab title', tabTypes[0].title(), '转笔')
  eq('guide entry', [tabTypes[0].guide[0].id, tabTypes[0].guide[0].order], ['pen-spin', 27])
  eq('two slot bodies', slotRegs.map((r) => r.descriptor.name), ['sidebar.right.pane.tab', 'sidebar.right.pane.tab.title'])
  eq('slot keys', slotRegs.map((r) => r.descriptor.key), ['pen-spin', 'pen-spin'])
  eq('slot locale ns', slotRegs.map((r) => r.descriptor.locale), ['penSpinView', 'penSpinView'])
  eq('locale registered', localeRegs.length === 1 && localeRegs[0].ns === 'penSpinView' && Boolean(localeRegs[0].table.zh.auditItems) && Boolean(localeRegs[0].table.en.auditItems), true)
  // The title function follows the current document language.
  sandbox.document = { documentElement: { getAttribute: () => 'en-US' } }
  eq('tab title en', tabTypes[0].title(), 'Pen spin')
  sandbox.document = { documentElement: { getAttribute: () => 'zh-CN' } }
  eq('tab title zh', tabTypes[0].title(), '转笔')

  // First-run auto-open: opens pen-spin once, records the localStorage flag, and
  // never opens again for the same profile.
  sandbox.localStorage = { store: {}, getItem(k) { return this.store[k] ?? null }, setItem(k, v) { this.store[k] = String(v) } }
  let opened = null
  const autoCtx = {
    effect(fn) { return fn() },
    locale: { register() { return () => {} } },
    sidebarRightTabs: { register() { return () => {} } },
    sidebarRight: { openTab(kind) { opened = kind } },
    slots: { inject(name, callback) { return callback() }, register() { return () => {} } },
  }
  mod.apply(autoCtx)
  await new Promise((resolve) => setTimeout(resolve, 700))
  eq('first-run auto-open', opened, 'pen-spin')
  eq('auto-open flag stored', sandbox.localStorage.store['pen-spin:auto-opened:v1'], '1')
  opened = null
  mod.apply(autoCtx)
  await new Promise((resolve) => setTimeout(resolve, 700))
  eq('no second auto-open', opened, null)
  delete sandbox.localStorage

  // Random finger-length robustness results (data/robustness.json): 6 random
  // hands, factors inside the human-range bounds, rates consistent with the
  // per-seed rows, and same-seed baselines matching data/summary.json.
  const robustnessPath = join(ROOT, 'data', 'robustness.json')
  if (existsSync(robustnessPath)) {
    const robust = JSON.parse(readFileSync(robustnessPath, 'utf8'))
    eq('robustness ok', robust.ok, true)
    eq('robustness hands', robust.hands.length, 5)
    eq('robustness seed count', robust.scheme.seeds.count, 128)
    const baseRange = robust.scheme.baseRange
    const phalanxRange = robust.scheme.phalanxRange
    let factorsOk = true
    let rowsOk = true
    for (const hand of robust.hands) {
      eq('hand factors count ' + hand.id, hand.factors.length, 22)
      for (const f of hand.factors) {
        const range = f.kind === 'base' ? baseRange : phalanxRange
        if (!(f.factor >= range[0] - 1e-6 && f.factor <= range[1] + 1e-6)) factorsOk = false
      }
      for (const cid of Object.keys(robust.summary)) {
        const r = hand.results[cid]
        const passed = r.results.filter((x) => x.passed).length
        if (r.passed !== passed || r.total !== r.results.length) rowsOk = false
        if (Math.abs(r.rate - passed / r.results.length) > 1e-3) rowsOk = false
      }
    }
    eq('hand factors within ranges', factorsOk, true)
    eq('per-hand rows consistent', rowsOk, true)
    for (const cid of Object.keys(robust.summary)) {
      const s = robust.summary[cid]
      let passed = 0
      let total = 0
      for (const hand of robust.hands) {
        passed += hand.results[cid].passed
        total += hand.results[cid].total
      }
      const entry = summary.policies.find((p) => p.id === cid)
      eq('robust baseline matches summary ' + cid, s.baseline.passed, entry.passed)
      eq('robust baseline total ' + cid, s.baseline.total, entry.total)
      const rates = robust.hands.map((hand) => hand.results[cid].rate)
      eq('robust meanRate ' + cid, s.meanRate, Math.round((rates.reduce((a, b) => a + b, 0) / rates.length) * 10000) / 10000)
      eq('robust total drops ' + cid, total, 640)
    }
    if (Array.isArray(robust.sweep)) {
      eq('sweep levels', robust.sweep.length, 6)
      eq('sweep amplitudes', robust.sweep.map((r) => r.amplitude).join(','), '0.02,0.03,0.05,0.08,0.1,0.15')
      eq('sweep totals', robust.sweep.map((r) => r.total).join(','), '96,96,96,96,96,640')
    }
  }
}

/* ---------------- report ---------------- */
if (failures.length) {
  console.error(`\n${failures.length} failure(s)`)
  process.exit(1)
}
console.log('pen-spin tests OK: summary/robustness invariants, client helpers, cached trajectories')
