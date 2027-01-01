/**
 * `pen-spin` — Host half of the right-sidebar "转笔" plugin.
 *
 * Routes (all under the authenticated `/pen-spin` prefix):
 *   GET  /pen-spin/state                  summary table (3 policies x 128 drops) + runtime info + version
 *   GET  /pen-spin/health                 cheap availability probe
 *   GET  /pen-spin/trajectory?policy&seed one drop's recorded frames (cached, ~1.5 s on a miss)
 *   GET  /pen-spin/version?dataRev&uiRev&hostRev&simRev  cheap revision probe for auto-refresh
 *
 * Auto-refresh contract: `/version` reports content revisions for the data
 * files (`dataRev`), the client bundle (`uiRev`), the Host half (`hostRev`)
 * and the simulation runtime (`simRev`).  A changed `uiRev` also calls
 * `clientModules.rebuilt('pen-spin')` so DSH's standard client HMR notifies
 * open pages.  Trajectory cache entries carry `cacheRev` and are recomputed
 * when the simulator, scene, policy script or hand factors change.
 *
 * The simulation logic lives in `runtime/simulate.py` (derived from
 * `unitree/eval.py` of Trinkle23897/beating-neural-nets).  The precomputed
 * summary in `data/summary.json` lets the tab render instantly; trajectories
 * are simulated on demand with the runtime venv and cached under
 * `.runtime/cache/`.  There is no native-window / viewer route.
 */
import { spawn } from 'node:child_process'
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

export const name = 'pen-spin'
export const inject = ['webServer']

const PREFIX = '/pen-spin'
const PLUGIN_DIR = path.dirname(fileURLToPath(import.meta.url))
const RUNTIME_DIR = path.join(PLUGIN_DIR, 'runtime')
const SUMMARY_FILE = path.join(PLUGIN_DIR, 'data', 'summary.json')
const ROBUSTNESS_FILE = path.join(PLUGIN_DIR, 'data', 'robustness.json')
const POLICIES_FILE = path.join(PLUGIN_DIR, 'data', 'policies.json')
const CLIENT_FILE = path.join(PLUGIN_DIR, 'client.js')
const HOST_FILE = path.join(PLUGIN_DIR, 'index.js')
const SCENE_FILE = path.join(RUNTIME_DIR, 'scene.npz')
const SIM_SCRIPT = path.join(RUNTIME_DIR, 'simulate.py')

function resolveConfig(config) {
  const raw = config !== null && typeof config === 'object' ? config : {}
  const stateDir = raw.stateDir
    ? path.resolve(String(raw.stateDir))
    : path.join(PLUGIN_DIR, '.runtime')
  const envPython = typeof process.env.PEN_SPIN_PYTHON === 'string' && process.env.PEN_SPIN_PYTHON.trim() !== ''
    ? process.env.PEN_SPIN_PYTHON.trim()
    : ''
  const pythonCandidates = [
    raw.pythonPath ? path.resolve(String(raw.pythonPath)) : '',
    envPython,
    path.join(stateDir, 'venv', 'bin', 'python'),
    '/tmp/bnn-mj-venv/bin/python',
  ].filter(Boolean)
  const pythonPath = pythonCandidates.find((p) => {
    try { return fs.existsSync(p) } catch { return false }
  }) || ''
  return {
    stateDir,
    cacheDir: path.join(stateDir, 'cache'),
    pythonPath,
    maxCacheFiles: Number.isFinite(raw.maxCacheFiles) ? Math.max(8, Math.floor(raw.maxCacheFiles)) : 48,
  }
}

function sendJson(response, status, value, method = 'GET') {
  try {
    const body = JSON.stringify(value)
    response.writeHead(status, {
      'content-type': 'application/json; charset=utf-8',
      'cache-control': 'no-store',
      'content-length': String(Buffer.byteLength(body)),
    })
    response.end(method === 'HEAD' ? '' : body)
  } catch {
    try { response.writeHead(500); response.end() } catch { /* socket gone */ }
  }
}

function readSummary() {
  try {
    return JSON.parse(fs.readFileSync(SUMMARY_FILE, 'utf8'))
  } catch {
    return null
  }
}

function readRobustness() {
  try {
    const data = JSON.parse(fs.readFileSync(ROBUSTNESS_FILE, 'utf8'))
    if (!data || data.ok !== true || !data.summary || !Array.isArray(data.hands)) return null
    return data
  } catch {
    return null
  }
}

function handById(handId) {
  const id = handId === null || handId === undefined || handId === '' ? 'nominal' : String(handId)
  if (id === 'nominal') return { id: 'nominal', factors: null }
  const robust = readRobustness()
  if (!robust) return null
  const hand = robust.hands.find((h) => h && h.id === id)
  if (!hand || !Array.isArray(hand.factors) || hand.factors.length !== 22) return null
  const factors = hand.factors.map((f) => Number(f && typeof f === 'object' ? f.factor : f))
  if (!factors.every((v) => Number.isFinite(v))) return null
  return { id: hand.id, factors }
}

/**
 * Policy script for one (policy row, hand) pair.  A row may override its
 * default script for a specific hand (e.g. the random hand-1 column of the
 * 16 mm row uses `365b-hand1.py`, a hand-adapted gesture table).  The cache
 * key of an overridden cell includes the script name + content hash, so a
 * retuned script never serves a stale trajectory and never collides with the
 * nominal-hand cache files (`traj-base-<seed>.json`).
 */
function scriptFor(policy, hand) {
  const overrides = policy && policy.handScripts && typeof policy.handScripts === 'object' ? policy.handScripts : {}
  const handId = hand && hand.id ? hand.id : ''
  const picked = handId && typeof overrides[handId] === 'string' && overrides[handId] ? overrides[handId] : ''
  const script = picked || (policy && policy.script) || '365b.py'
  const baseScript = (policy && policy.script) || '365b.py'
  const file = path.join(RUNTIME_DIR, 'policies', path.basename(script))
  let tag = ''
  if (script !== baseScript) {
    const stem = path.basename(script, '.py')
    let hash = ''
    try { hash = crypto.createHash('sha1').update(fs.readFileSync(file)).digest('hex').slice(0, 8) } catch { hash = '' }
    tag = '-' + stem + (hash ? '-' + hash : '')
  }
  return { script, file, tag }
}

/* ------------------------------------------------------------------ *
 * Content revisions (auto-refresh)
 * ------------------------------------------------------------------ */

const CONTENT_REVS = new Map()

function fileStamp(file) {
  try {
    const st = fs.statSync(file)
    return String(st.mtimeMs) + ':' + String(st.ctimeMs) + ':' + String(st.size)
  } catch {
    return '0:0:0'
  }
}

/** Content hash cached by stat stamp: a rewrite changes the stamp and rehashes. */
function contentRev(file, length = 12) {
  const stamp = fileStamp(file)
  const prev = CONTENT_REVS.get(file)
  if (prev !== undefined && prev.stamp === stamp) return prev.rev
  let rev = '0'
  try { rev = crypto.createHash('sha1').update(fs.readFileSync(file)).digest('hex').slice(0, length) } catch { rev = '0' }
  CONTENT_REVS.set(file, { stamp, rev })
  return rev
}

function hashParts(domain, parts, length = 12) {
  const hash = crypto.createHash('sha1').update(domain).update('\0')
  for (const part of parts) hash.update(String(part)).update('\0')
  return hash.digest('hex').slice(0, length)
}

/** Global simulation-runtime revision: simulator, scene, policy scripts, hand factors. */
function simulationRuntimeRev() {
  const policyDir = path.join(RUNTIME_DIR, 'policies')
  let policyNames = []
  try { policyNames = fs.readdirSync(policyDir).filter((f) => f.endsWith('.py')).sort() } catch { policyNames = [] }
  return hashParts('pen-spin-sim', [
    contentRev(SIM_SCRIPT),
    fileStamp(SCENE_FILE),
    contentRev(ROBUSTNESS_FILE),
    ...policyNames.map((f) => f + '=' + contentRev(path.join(policyDir, f))),
  ])
}

/** Per-cell trajectory cache revision (policy script + hand factors + simulator). */
function cellCacheRev(policy, hand, scriptInfo) {
  return hashParts('pen-spin-cell', [
    contentRev(SIM_SCRIPT),
    fileStamp(SCENE_FILE),
    contentRev(scriptInfo.file),
    scriptInfo.script,
    String(policy && policy.id || ''),
    policy && policy.thick ? 'thick' : 'thin',
    hand ? hand.id : '',
    hand && hand.factors ? JSON.stringify(hand.factors) : 'nominal',
  ])
}

function runProcess(command, args, { cwd, timeoutMs = 60_000, maxBuffer = 4 * 1024 * 1024 } = {}) {
  return new Promise((resolve) => {
    const child = spawn(command, args, { cwd, stdio: ['ignore', 'pipe', 'pipe'] })
    let stdout = ''
    let stderr = ''
    let settled = false
    const timer = setTimeout(() => {
      if (settled) return
      settled = true
      try { child.kill('SIGKILL') } catch { /* ignore */ }
      resolve({ ok: false, code: null, stdout, stderr: stderr + '\n[timeout]', timedOut: true })
    }, timeoutMs)
    child.stdout.on('data', (chunk) => {
      stdout += chunk.toString('utf8')
      if (stdout.length > maxBuffer) stdout = stdout.slice(-maxBuffer)
    })
    child.stderr.on('data', (chunk) => {
      stderr += chunk.toString('utf8')
      if (stderr.length > 64 * 1024) stderr = stderr.slice(-64 * 1024)
    })
    child.on('error', (error) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      resolve({ ok: false, code: null, stdout, stderr: stderr + '\n' + String(error && error.message ? error.message : error), error })
    })
    child.on('close', (code) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      resolve({ ok: code === 0, code, stdout, stderr })
    })
  })
}

export function apply(ctx, config = {}) {
  const settings = resolveConfig(config)
  const inflight = new Map()

  const clientModulesService = () => {
    try { return typeof ctx.get === 'function' ? ctx.get('clientModules') : null } catch { return null }
  }

  /**
   * Revision snapshot for auto-refresh.  Calling `clientModules.rebuilt` when
   * the client bundle changed also publishes the DSH HMR `rebuilt` event, so
   * open pages swap to the new bundle with the standard mechanism.
   */
  const versionInfo = () => {
    let uiRev = ''
    let uiReloadable = false
    try {
      const mods = clientModulesService()
      if (mods && typeof mods.rebuilt === 'function') {
        const rev = mods.rebuilt('pen-spin')
        if (rev) { uiRev = String(rev); uiReloadable = true }
      }
    } catch { /* fall back to a content hash */ }
    if (!uiRev) uiRev = contentRev(CLIENT_FILE)
    return {
      dataRev: hashParts('pen-spin-data', [contentRev(SUMMARY_FILE), contentRev(ROBUSTNESS_FILE), contentRev(POLICIES_FILE)]),
      uiRev,
      uiReloadable,
      hostRev: contentRev(HOST_FILE),
      simRev: simulationRuntimeRev(),
      at: new Date().toISOString(),
    }
  }

  const runtimeInfo = () => ({
    pythonAvailable: settings.pythonPath !== '',
    pythonPath: settings.pythonPath,
    summaryFile: SUMMARY_FILE,
    cacheDir: settings.cacheDir,
    platform: process.platform,
  })

  function ensureCacheDir() {
    try { fs.mkdirSync(settings.cacheDir, { recursive: true }) } catch { /* ignore */ }
  }

  function policyById(summary, id) {
    if (!summary || !Array.isArray(summary.policies)) return null
    return summary.policies.find((p) => p && p.id === id) || null
  }

  function seedAllowed(summary, seed) {
    const range = summary && summary.scene && summary.scene.seeds
    if (!range) return Number.isInteger(seed) && seed >= 0 && seed <= 1_000_000_000
    return Number.isInteger(seed) && seed >= range.start && seed < range.start + range.count
  }

  async function trajectoryFor(policyId, seed, handId) {
    const summary = readSummary()
    const policy = policyById(summary, policyId)
    if (!summary || !policy) return { status: 404, body: { ok: false, error: { code: 'unknown-policy', message: '未知策略：' + String(policyId) } } }
    if (!seedAllowed(summary, seed)) {
      return { status: 400, body: { ok: false, error: { code: 'bad-seed', message: '种子需在 845230–845357 之间' } } }
    }
    const hand = handById(handId)
    if (!hand) {
      return { status: 404, body: { ok: false, error: { code: 'unknown-hand', message: '未知手型：' + String(handId) } } }
    }
    ensureCacheDir()
    const scriptInfo = scriptFor(policy, hand)
    const cacheRev = cellCacheRev(policy, hand, scriptInfo)
    const handSuffix = hand.id === 'nominal' ? '' : '-' + hand.id
    const cacheFile = path.join(settings.cacheDir, `traj-${policyId}-${seed}${handSuffix}${scriptInfo.tag}.json`)
    if (fs.existsSync(cacheFile)) {
      try {
        const cached = JSON.parse(fs.readFileSync(cacheFile, 'utf8'))
        // Old caches (no cacheRev) and caches from an older runtime are stale.
        if (cached && cached.cacheRev === cacheRev) {
          cached.cached = true
          return { status: 200, body: cached }
        }
      } catch { /* stale cache: recompute */ }
    }
    if (!settings.pythonPath) {
      return { status: 503, body: { ok: false, error: { code: 'runtime-missing', message: '找不到 MuJoCo 运行时 Python（.runtime/venv/bin/python），无法现场仿真。' } } }
    }
    const key = `${policyId}:${seed}:${hand.id}`
    if (inflight.has(key)) return inflight.get(key)
    const job = (async () => {
      const started = Date.now()
      const policyFile = scriptInfo.file
      const args = [
        SIM_SCRIPT,
        'trajectory',
        '--policy', policyFile,
        '--policy-id', policyId,
        '--seed', String(seed),
      ]
      if (policy.thick) args.push('--thick')
      if (hand.factors) args.push('--hand-factors', JSON.stringify(hand.factors), '--hand-id', hand.id)
      const result = await runProcess(settings.pythonPath, args, { cwd: RUNTIME_DIR, timeoutMs: 60_000 })
      if (!result.ok) {
        return {
          status: 500,
          body: {
            ok: false,
            error: {
              code: 'simulate-failed',
              message: '仿真脚本失败：' + (result.stderr || result.stdout || 'unknown error').slice(-600),
            },
          },
        }
      }
      let parsed
      try {
        parsed = JSON.parse(result.stdout)
      } catch {
        return { status: 500, body: { ok: false, error: { code: 'bad-output', message: '仿真脚本输出不是合法 JSON' } } }
      }
      parsed.policy = policyId
      parsed.policyLabel = policy.policyLabel || policy.shortLabel || policyId
      parsed.policyScript = scriptInfo.script
      parsed.penDiameterMm = policy.penDiameterMm || null
      parsed.hand = hand.id
      parsed.handFactors = hand.factors || null
      parsed.cacheRev = cacheRev
      try {
        fs.writeFileSync(cacheFile, JSON.stringify(parsed))
        pruneCache()
      } catch { /* cache write is best-effort */ }
      parsed.cached = false
      parsed.ms = Date.now() - started
      return { status: 200, body: parsed }
    })()
    inflight.set(key, job)
    try { return await job } finally { inflight.delete(key) }
  }

  function pruneCache() {
    try {
      const files = fs.readdirSync(settings.cacheDir)
        .filter((f) => /^traj-.+\.json$/.test(f))
        .map((f) => ({ f, t: fs.statSync(path.join(settings.cacheDir, f)).mtimeMs }))
        .sort((a, b) => b.t - a.t)
      for (const { f } of files.slice(settings.maxCacheFiles)) {
        try { fs.unlinkSync(path.join(settings.cacheDir, f)) } catch { /* ignore */ }
      }
    } catch { /* ignore */ }
  }

  async function handle(request, response) {
    const method = String(request.method || 'GET').toUpperCase()
    let url
    try { url = new URL(String(request.url || '/'), 'http://pen-spin.invalid') } catch {
      sendJson(response, 400, { ok: false, error: { code: 'bad-url', message: 'bad url' } })
      return
    }
    const pathname = url.pathname
    if (pathname === PREFIX + '/health' && (method === 'GET' || method === 'HEAD')) {
      const summary = readSummary()
      sendJson(response, 200, {
        ok: true,
        runtime: runtimeInfo(),
        summary: summary ? { generatedAt: summary.generatedAt, seeds: summary.scene.seeds, policies: summary.policies.map((p) => ({ id: p.id, passed: p.passed, total: p.total })) } : null,
        ...versionInfo(),
      }, method)
      return
    }
    if (pathname === PREFIX + '/state' && (method === 'GET' || method === 'HEAD')) {
      const summary = readSummary()
      if (!summary) {
        sendJson(response, 503, {
          ok: false,
          error: { code: 'summary-missing', message: '缺少 data/summary.json；请运行 runtime/simulate.py summary 重新生成。' },
        }, method)
        return
      }
      sendJson(response, 200, { ok: true, summary, robustness: readRobustness(), runtime: runtimeInfo(), ...versionInfo() }, method)
      return
    }
    if (pathname === PREFIX + '/version' && (method === 'GET' || method === 'HEAD')) {
      const current = versionInfo()
      const unchanged = url.searchParams.get('dataRev') === current.dataRev
        && url.searchParams.get('uiRev') === current.uiRev
        && url.searchParams.get('hostRev') === current.hostRev
        && url.searchParams.get('simRev') === current.simRev
      sendJson(response, 200, unchanged ? { ok: true, unchanged: true, at: current.at } : { ok: true, unchanged: false, ...current }, method)
      return
    }
    if (pathname === PREFIX + '/trajectory' && (method === 'GET' || method === 'HEAD')) {
      const policy = url.searchParams.get('policy') || ''
      const seed = Number(url.searchParams.get('seed'))
      const hand = url.searchParams.get('hand') || 'nominal'
      const result = await trajectoryFor(policy, seed, hand)
      sendJson(response, result.status, result.body, method)
      return
    }
    sendJson(response, 404, { ok: false, error: { code: 'not-found', message: '未知的 pen-spin 路由：' + pathname } })
  }

  ctx.effect(() => ctx.webServer.register({
    kind: 'prefix',
    path: PREFIX,
    handler: handle,
  }), 'pen-spin: host routes')
}

export default { name, inject, apply }
