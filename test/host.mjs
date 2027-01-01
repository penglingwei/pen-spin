#!/usr/bin/env node
/**
 * Host-half checks without the DSH HTTP server: mount `index.js` against a
 * fake webServer, call the route handler with mocked node:http objects, and
 * exercise /health, /state and /trajectory (cache hit + miss).  The real
 * server adds the owner-auth admission; the handler itself owns routing,
 * validation, simulation and cache behaviour.
 *
 *   node test/host.mjs
 */
import { EventEmitter } from 'node:events'
import { existsSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { apply } from '../index.js'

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

let route = null
// Fake client module registry: `/version` asks it to publish a rebuilt bundle
// and reflects its revision in `uiRev`.
let fakeUiRev = 'ui-test-a'
let rebuiltCalls = 0
const ctx = {
  effect(fn) { return fn() },
  webServer: { register(next) { route = next; return () => {} } },
  get(name) {
    if (name === 'clientModules') {
      return { rebuilt(id) { rebuiltCalls += 1; return id === 'pen-spin' ? fakeUiRev : undefined } }
    }
    return undefined
  },
}
apply(ctx, {})
check('route registered', route && route.kind === 'prefix' && route.path === '/pen-spin' && typeof route.handler === 'function')

function invoke({ method = 'GET', url = '/', body = null, headers = {} }) {
  return new Promise((resolve, reject) => {
    const req = new EventEmitter()
    req.method = method
    req.url = url
    req.headers = Object.assign({ host: '127.0.0.1:3082' }, headers)
    req.destroy = () => {}
    const res = {
      status: 0,
      headers: null,
      chunks: [],
      writeHead(status, responseHeaders) { this.status = status; this.headers = responseHeaders || {} },
      end(chunk) { if (chunk) this.chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk))); resolve({ status: this.status, headers: this.headers, text: Buffer.concat(this.chunks).toString('utf8') }) },
      write() {},
    }
    Promise.resolve(route.handler(req, res, { principal: { kind: 'owner' } })).catch(reject)
    if (body !== null && body !== undefined) {
      const text = typeof body === 'string' ? body : JSON.stringify(body)
      setImmediate(() => {
        req.emit('data', Buffer.from(text))
        req.emit('end')
      })
    } else {
      setImmediate(() => req.emit('end'))
    }
  })
}

const health = await invoke({ url: '/pen-spin/health' })
const healthBody = JSON.parse(health.text)
eq('health status', health.status, 200)
check('health python', healthBody.ok === true && healthBody.runtime.pythonAvailable === true, health.text.slice(0, 200))
eq('health policies', healthBody.summary.policies.map((p) => p.id), ['base', 'thick-base', 'thick-adj'])

const state = await invoke({ url: '/pen-spin/state' })
const stateBody = JSON.parse(state.text)
eq('state status', state.status, 200)
check('state summary', stateBody.ok === true && stateBody.summary.policies.length === 3 && stateBody.summary.policies[0].results.length === 128)
check('state runtime', stateBody.runtime && stateBody.runtime.pythonAvailable === true)
check('state robustness', stateBody.robustness && stateBody.robustness.hands.length === 5 && stateBody.robustness.scheme.seeds.count === 128 && stateBody.robustness.summary.base.handRates['hand-1'] === 0.9609)
const handRates = stateBody.robustness.summary
const adaptedCells = [['base','hand-2'],['base','hand-4'],['base','hand-5'],['thick-base','hand-1'],['thick-base','hand-2'],['thick-base','hand-4'],['thick-base','hand-5'],['thick-adj','hand-1'],['thick-adj','hand-2'],['thick-adj','hand-4'],['thick-adj','hand-5']]
check('adapted hands at or above 80%', adaptedCells.every(([c,h]) => handRates[c].handRates[h] >= 0.8), JSON.stringify(adaptedCells.map(([c,h]) => [c,h,handRates[c].handRates[h]])))
check('state hand-1 adapted script', stateBody.robustness && stateBody.robustness.scheme.handScripts && stateBody.robustness.scheme.handScripts.base && stateBody.robustness.scheme.handScripts.base['hand-1'] === '365b-hand1.py' && stateBody.summary.policies.find((p) => p.id === 'base').handScripts['hand-1'] === '365b-hand1.py')
const hsScheme = stateBody.robustness.scheme.handScripts
const hsSummary = stateBody.summary.policies.find((p) => p.id === 'base').handScripts
check('handScripts covers adapted cells', hsScheme.base['hand-2'] === '365b-hand2.py' && hsScheme.base['hand-4'] === '365b-hand4.py' && hsScheme.base['hand-5'] === '365b-hand5.py' && hsScheme['thick-base']['hand-1'] === '365b-thick-base-hand1.py' && hsScheme['thick-base']['hand-2'] === '365b-thick-base-hand2.py' && hsScheme['thick-base']['hand-4'] === '365b-thick-base-hand4.py' && hsScheme['thick-base']['hand-5'] === '365b-thick-base-hand5.py' && hsScheme['thick-adj']['hand-1'] === '365b-thick-adj-hand1.py' && hsScheme['thick-adj']['hand-2'] === '365b-thick-adj-hand2.py' && hsScheme['thick-adj']['hand-4'] === '365b-thick-adj-hand4.py' && hsScheme['thick-adj']['hand-5'] === '365b-thick-adj-hand5.py' && hsSummary['hand-2'] === '365b-hand2.py' && hsSummary['hand-5'] === '365b-hand5.py' && stateBody.summary.policies.find((p) => p.id === 'thick-adj').handScripts['hand-5'] === '365b-thick-adj-hand5.py', JSON.stringify(hsScheme))
const h1Base = stateBody.robustness ? stateBody.robustness.hands.find((h) => h.id === 'hand-1').results.base : { results: [] }
check('hand-1 base results', h1Base.passed === 123 && h1Base.total === 128 && h1Base.script === '365b-hand1.py')

/* ---------------- auto-refresh version contract ---------------- */
const ver0 = JSON.parse((await invoke({ url: '/pen-spin/version' })).text)
check('version shape', ver0.ok === true && ver0.unchanged === false && /^[0-9a-f]{12}$/.test(ver0.dataRev) && ver0.uiRev === 'ui-test-a' && ver0.uiReloadable === true && /^[0-9a-f]{12}$/.test(ver0.hostRev) && /^[0-9a-f]{12}$/.test(ver0.simRev), JSON.stringify(ver0))
check('state carries version', stateBody.dataRev === ver0.dataRev && stateBody.uiRev === ver0.uiRev && stateBody.uiReloadable === true && stateBody.hostRev === ver0.hostRev && stateBody.simRev === ver0.simRev)
check('health carries version', healthBody.dataRev === ver0.dataRev && healthBody.simRev === ver0.simRev && healthBody.uiRev === ver0.uiRev)
const verQuery = (v) => '/pen-spin/version?dataRev=' + v.dataRev + '&uiRev=' + v.uiRev + '&hostRev=' + v.hostRev + '&simRev=' + v.simRev
const verSame = JSON.parse((await invoke({ url: verQuery(ver0) })).text)
check('version unchanged is tiny', verSame.ok === true && verSame.unchanged === true && verSame.dataRev === undefined && verSame.uiRev === undefined, JSON.stringify(verSame))
fakeUiRev = 'ui-test-b'
const verUi = JSON.parse((await invoke({ url: verQuery(ver0) })).text)
check('version uiRev change flagged', verUi.ok === true && verUi.unchanged === false && verUi.uiRev === 'ui-test-b' && verUi.dataRev === ver0.dataRev && verUi.simRev === ver0.simRev && rebuiltCalls > 0, JSON.stringify(verUi))
fakeUiRev = 'ui-test-a'
const policiesPath = join(ROOT, 'data/policies.json')
const policiesOrig = readFileSync(policiesPath, 'utf8')
try {
  writeFileSync(policiesPath, policiesOrig + '\n')
  const verData = JSON.parse((await invoke({ url: verQuery(ver0) })).text)
  check('version dataRev changes on data edit', verData.ok === true && verData.unchanged === false && verData.dataRev !== ver0.dataRev && verData.uiRev === ver0.uiRev && verData.simRev === ver0.simRev, JSON.stringify(verData))
  const stateEdited = JSON.parse((await invoke({ url: '/pen-spin/state' })).text)
  check('state dataRev follows data edit', stateEdited.dataRev === verData.dataRev && stateEdited.uiRev === ver0.uiRev)
} finally {
  writeFileSync(policiesPath, policiesOrig)
}
const verRestored = JSON.parse((await invoke({ url: verQuery(ver0) })).text)
check('dataRev returns after restore', verRestored.unchanged === true && verRestored.ok === true)

const cached = await invoke({ url: '/pen-spin/trajectory?policy=base&seed=845230' })
const cachedBody = JSON.parse(cached.text)
eq('cached trajectory status', cached.status, 200)
check('cached trajectory shape', cachedBody.ok !== false && cachedBody.passed === true && cachedBody.frameCount === 1501 && cachedBody.cached === true, cached.text.slice(0, 200))
check('cached trajectory meta', cachedBody.seed === 845230 && cachedBody.policy === 'base' && cachedBody.turns > 30 && Array.isArray(cachedBody.bodyParents) && cachedBody.bodyParents.length === 24)

const missSeed = 845247
const missFile = join(ROOT, '.runtime/cache/traj-thick-base-' + missSeed + '.json')
rmSync(missFile, { force: true })
const t0 = Date.now()
const miss = await invoke({ url: '/pen-spin/trajectory?policy=thick-base&seed=' + missSeed })
const missMs = Date.now() - t0
const missBody = JSON.parse(miss.text)
eq('miss trajectory status', miss.status, 200)
check('miss trajectory computed', miss.ok !== false && missBody.cached === false && missBody.seed === missSeed && missBody.policy === 'thick-base' && missBody.frameCount === 1501, miss.text.slice(0, 200))
check('miss trajectory cached to disk', existsSync(missFile))
check('miss simulated within budget', missMs < 60000, missMs + 'ms')
const again = await invoke({ url: '/pen-spin/trajectory?policy=thick-base&seed=' + missSeed })
const againBody = JSON.parse(again.text)
check('second call cached', again.status === 200 && againBody.cached === true)

// Random-hand replay: hand-1 × 16 mm uses the hand-adapted script
// 365b-hand1.py.  A passing and a failing seed must reproduce the robustness
// table, carry the script name, and cache under a script-tagged key (the hash
// suffix changes when the script is retuned).  The override is scoped to
// hand-1: hand-2 still runs the stock 365b.py.
const cacheDir = join(ROOT, '.runtime/cache')
const rmCachePrefix = (prefix) => {
  for (const f of readdirSync(cacheDir)) if (f.startsWith(prefix)) rmSync(join(cacheDir, f), { force: true })
}
const h1Pass = h1Base.results.find((r) => r.passed)
const h1Fail = h1Base.results.find((r) => !r.passed)
check('hand-1 has pass and fail rows', Boolean(h1Pass) && Boolean(h1Fail))
const h1Prefix = (seed) => 'traj-base-' + seed + '-hand-1-365b-hand1-'
rmCachePrefix(h1Prefix(h1Pass.seed))
rmCachePrefix(h1Prefix(h1Fail.seed))
const handPass = await invoke({ url: '/pen-spin/trajectory?policy=base&seed=' + h1Pass.seed + '&hand=hand-1' })
const handPassBody = JSON.parse(handPass.text)
check('hand replay pass', handPass.status === 200 && handPassBody.passed === true && handPassBody.hand === 'hand-1' && handPassBody.policyScript === '365b-hand1.py' && Math.abs(handPassBody.turns - h1Pass.turns) < 1e-6 && Array.isArray(handPassBody.handFactors) && handPassBody.handFactors.length === 22 && handPassBody.frameCount === 1501, handPass.text.slice(0, 240))
check('hand replay cached to disk', readdirSync(cacheDir).some((f) => f.startsWith(h1Prefix(h1Pass.seed))))
const handFail = await invoke({ url: '/pen-spin/trajectory?policy=base&seed=' + h1Fail.seed + '&hand=hand-1' })
const handFailBody = JSON.parse(handFail.text)
check('hand replay fail', handFail.status === 200 && handFailBody.passed === false && handFailBody.hand === 'hand-1' && handFailBody.policyScript === '365b-hand1.py' && Math.abs(handFailBody.turns - h1Fail.turns) < 1e-6 && handFailBody.hitTime !== null, handFail.text.slice(0, 240))
const handAgain = await invoke({ url: '/pen-spin/trajectory?policy=base&seed=' + h1Pass.seed + '&hand=hand-1' })
check('hand replay cached', handAgain.status === 200 && JSON.parse(handAgain.text).cached === true)
// hand-2 × 16 mm now uses the adapted 365b-hand2.py script; a passing and a
// failing seed must reproduce the robustness table and cache under the
// script-tagged key.  thick-base × hand-1 exercises a thick-row override.
const h2Base = stateBody.robustness.hands.find((h) => h.id === 'hand-2').results.base
const h2Pass = h2Base.results.find((r) => r.passed)
const h2Fail = h2Base.results.find((r) => !r.passed)
check('hand-2 has pass and fail rows', Boolean(h2Pass) && Boolean(h2Fail))
const h2Prefix = (seed) => 'traj-base-' + seed + '-hand-2-365b-hand2-'
rmCachePrefix(h2Prefix(h2Pass.seed))
const hand2Pass = await invoke({ url: '/pen-spin/trajectory?policy=base&seed=' + h2Pass.seed + '&hand=hand-2' })
const hand2PassBody = JSON.parse(hand2Pass.text)
check('hand-2 adapted replay pass', hand2Pass.status === 200 && hand2PassBody.passed === true && hand2PassBody.hand === 'hand-2' && hand2PassBody.policyScript === '365b-hand2.py' && Math.abs(hand2PassBody.turns - h2Pass.turns) < 1e-6, hand2Pass.text.slice(0, 240))
check('hand-2 replay cached to disk', readdirSync(cacheDir).some((f) => f.startsWith(h2Prefix(h2Pass.seed))))
const hand2Fail = await invoke({ url: '/pen-spin/trajectory?policy=base&seed=' + h2Fail.seed + '&hand=hand-2' })
const hand2FailBody = JSON.parse(hand2Fail.text)
check('hand-2 adapted replay fail', hand2Fail.status === 200 && hand2FailBody.passed === false && hand2FailBody.policyScript === '365b-hand2.py' && Math.abs(hand2FailBody.turns - h2Fail.turns) < 1e-6 && hand2FailBody.hitTime !== null, hand2Fail.text.slice(0, 240))
const tbH1 = stateBody.robustness.hands.find((h) => h.id === 'hand-1').results['thick-base']
const tbPass = tbH1.results.find((r) => r.passed)
check('thick-base hand-1 has a pass row', Boolean(tbPass))
const tbPrefix = (seed) => 'traj-thick-base-' + seed + '-hand-1-365b-thick-base-hand1-'
rmCachePrefix(tbPrefix(tbPass.seed))
const tbReplay = await invoke({ url: '/pen-spin/trajectory?policy=thick-base&seed=' + tbPass.seed + '&hand=hand-1' })
const tbReplayBody = JSON.parse(tbReplay.text)
check('thick-base hand-1 adapted replay', tbReplay.status === 200 && tbReplayBody.passed === true && tbReplayBody.policyScript === '365b-thick-base-hand1.py' && Math.abs(tbReplayBody.turns - tbPass.turns) < 1e-6, tbReplay.text.slice(0, 240))
const handBad = await invoke({ url: '/pen-spin/trajectory?policy=base&seed=845230&hand=hand-99' })
check('unknown hand 404', handBad.status === 404 && JSON.parse(handBad.text).error.code === 'unknown-hand', handBad.text.slice(0, 200))

// Trajectory cache is validated against cacheRev (simulator/scene/script/hand
// factors): a stale revision re-simulates and rewrites the cache.
const cacheFile230 = join(ROOT, '.runtime/cache/traj-base-845230.json')
const raw230 = JSON.parse(readFileSync(cacheFile230, 'utf8'))
const goodCacheRev = raw230.cacheRev
check('trajectory cache carries cacheRev', typeof goodCacheRev === 'string' && /^[0-9a-f]{12}$/.test(goodCacheRev), String(goodCacheRev))
raw230.cacheRev = 'stale0000000'
writeFileSync(cacheFile230, JSON.stringify(raw230))
const restale = await invoke({ url: '/pen-spin/trajectory?policy=base&seed=845230' })
const restaleBody = JSON.parse(restale.text)
check('stale cacheRev recomputed', restale.status === 200 && restaleBody.cached === false && restaleBody.cacheRev === goodCacheRev && restaleBody.passed === true, restale.text.slice(0, 200))
const reCached = await invoke({ url: '/pen-spin/trajectory?policy=base&seed=845230' })
check('recomputed cache hit', reCached.status === 200 && JSON.parse(reCached.text).cached === true)

const badPolicy = await invoke({ url: '/pen-spin/trajectory?policy=nope&seed=845230' })
eq('unknown policy 404', badPolicy.status, 404)
const badSeed = await invoke({ url: '/pen-spin/trajectory?policy=base&seed=1' })
eq('bad seed 400', badSeed.status, 400)
if (failures.length) {
  console.error(`\n${failures.length} failure(s)`)
  process.exit(1)
}
console.log('pen-spin host tests OK: health, state, version/auto-refresh, trajectory cache hit/miss + cacheRev, validation, no viewer route')
