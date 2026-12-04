/** In-memory protocol controls only: transformed archives are NOT measurements. */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { executionPlacement, metrics, providerPeak } from '../scripts/research-scorecard.mjs';
import { adaptedCohorts } from '../scripts/research-scorecard-adapters.mjs';
import { memoryBudgetRows, leaders } from '../lib/research-rankings.mjs';

const root = fileURLToPath(new URL('../../', import.meta.url));
const read = (file) => fs.readFileSync(root + file);
const hash = (value) => createHash('sha256').update(value).digest('hex');
const names = ['maintained', 'coupled-serial-u32', 'coupled-parallel-uniform_residues'];
const priority = ['client.peak_rss', 'client.cold_cpu', 'preparation.cold_cpu', 'preparation.peak_rss',
  'response.ttft', 'response.decode_tps', 'network.all_link_stream_bytes', 'network.covered_body_bytes',
  'request.0.full', 'target.latency', 'process.peak_rss'];
const old = JSON.parse(read('docs/data/research/benchmark-cohorts.json')).adapted_cohorts
  .find((entry) => entry.adapter === 'private-boundary-decode-v1');
const archive = JSON.parse(read(old.report)), archivePlan = JSON.parse(read(old.plan));
const factory = 'benchmarks/research/private_boundary_decode_confirmation.py';
const driver = 'scripts/benchmark_private_boundary_decode_confirmation.py';
const helpers = { executionPlacement, metrics, providerPeak };
const canonical = (v, key = '') => {
  if (Array.isArray(v)) return `[${v.map((x) => canonical(x)).join(',')}]`;
  if (v && typeof v === 'object') return `{${Object.keys(v).sort().map((k) => `${JSON.stringify(k)}:${canonical(v[k], k)}`).join(',')}}`;
  if (Number.isInteger(v) && ['download_mbps', 'upload_mbps'].includes(key)) return `${v}.0`;
  return JSON.stringify(v);
};
const digest = (v) => hash(canonical(v));
const median = (v) => v.includes(null) ? null : [...v].sort((a, b) => a - b)[1];
const metric = (row, id) => row.metrics.find((m) => m.id === id).value;
const arm = (f, name) => f.document.results.filter((row) => row.execution.case.name === name);
const measured = (f, name, id) => arm(f, name).map((row) => metric(row, id));

function fixture(cap = 8, output = cap, burned = 0, discarded = 0) {
  const document = structuredClone(archive);
  document.suite.name = 'private-boundary-decode-confirmation-v1';
  document.suite.sampling.timeout_seconds = 3600;
  document.suite.cases = document.suite.cases.filter((c) => names.includes(c.name));
  for (const c of document.suite.cases) {
    c.target.parameters.scenario.max_output_tokens = cap;
    c.target.parameters.model.experiment.budget.max_new_tokens = cap;
  }
  document.results = document.results.filter((r) => names.includes(r.execution.case.name));
  const suiteHash = digest(document.suite), count = output + Number(output < cap);
  for (const row of document.results) {
    const e = row.execution;
    e.case = structuredClone(document.suite.cases.find((c) => c.name === e.case.name));
    e.sampling = structuredClone(document.suite.sampling);
    e.suite_digest = suiteHash; e.case_digest = digest(e.case);
    row.configuration_digest = hash('pllm.benchmark_target.v1\0' + canonical(e.case.target));
    const report = e.details.report, run = report.runs[0], p = run.privacy, binding = e.details.response_state_audit.bindings[0];
    report.configuration.max_output_tokens = cap; run.max_output_tokens = cap;
    run.tokens.output_tokens = output; run.tokens.total_tokens = 150 + output;
    run.generation.response_status = output < cap ? 'completed' : 'incomplete';
    binding.selections = Array.from({ length: count }, (_, i) => ({ ...structuredClone(binding.selections[Math.min(i, 7)]),
      position: 150 + i, cache_lengths: binding.selections[0].cache_lengths.map(() => 150 + i) }));
    e.oracle.checked_values = binding.selections.reduce((sum, s) => sum + s.checked_values, 0);
    p.generation_output_tokens = output; p.generation_requested_output_tokens = cap;
    p.generation_executed_decode_steps = count - 1;
    if (e.case.name !== 'maintained') { p.private_boundary_head_calls = count; p.private_boundary_lookup_rows = 150 + count - 1; }
    p.prepared_stage_rows_claimed -= burned + discarded; p.prepared_stage_rows_burned += burned;
    p.prepared_stage_rows_reserved -= discarded; p.prepared_stage_rows_discarded += discarded;
    report.prepared_material_accounting.counts.claimed -= burned + discarded;
    report.prepared_material_accounting.counts.burned += burned;
    report.prepared_material_accounting.counts.reserved -= discarded;
    report.prepared_material_accounting.counts.discarded += discarded;
    for (const m of row.metrics.filter((m) => ['request.0.decode_tps', 'response.decode_tps'].includes(m.id))) {
      m.denominator.value = output - 1;
      if (output === 1) Object.assign(m, { value: null, origin: 'not_available', sample_count: 0, unavailable_reason: 'measurement unavailable' });
      else { m.value = (output - 1) / run.durations.generation_seconds; run.durations.tokens_per_second = m.value; }
    }
  }
  const report = document.results[0].execution.details.report;
  const plan = { schema: 'pllm.private_boundary_decode_confirmation_plan.v1', tiny: false, output_cap: cap,
    source_lock_digest: report.configuration.source_lock_digest, suite: structuredClone(document.suite),
    public_input_counts: { '150': 150 }, preflight: names.map((name) => ({ case: name, admission: { admitted: true } })),
    frozen_sources: { ...archivePlan.frozen_sources, [driver]: hash(read(driver)), [factory]: hash(read(factory)) } };
  const spec = { ...old, id: 'test-only-confirmation', adapter: 'private-boundary-decode-confirmation-v1', evidenceTier: 'confirmation',
    report: 'in-memory/report.json', plan: 'in-memory/plan.json',
    replay_file: driver, replay_sha256: hash(read(driver)), frozen_factory: { file: factory, sha256: hash(read(factory)) } };
  return { document, plan, spec };
}

function evaluate(f, corruptRead = null) {
  const spec = { ...f.spec }, files = new Map();
  for (const [field, value, digestField] of [['report', f.document, 'sha256'], ['plan', f.plan, 'plan_sha256']]) {
    const raw = Buffer.from(JSON.stringify(value)); files.set(spec[field], raw); spec[digestField] = hash(raw);
  }
  return adaptedCohorts(spec, (path) => corruptRead?.(path) ?? files.get(path) ?? read(path), helpers);
}
const boundary = (f) => f.document.results.findLast((r) => r.execution.case.name === names[2]);

const initialHash = '2720640b8928f044cc65b6f2b361b5d88882202a323de4fe34a28f2fd007772c';
function historicalSourceFixture() {
  const f = fixture();
  f.plan.frozen_sources[factory] = initialHash;
  f.spec.frozen_factory = { file: factory, sha256: initialHash };
  return f;
}

test('historical confirmation uses recorded source identity without copied helpers', () => {
  const f = historicalSourceFixture(), before = structuredClone(f);
  const [view] = evaluate(f, (path) => {
    assert.ok(!path.endsWith('.py'), 'must not read live or copied sources');
    return null;
  });
  assert.deepEqual(f, before);
  for (const row of view.rows) {
    assert.equal(row.file, factory);
    assert.equal(row.fileSha256, initialHash);
    assert.equal(row.replay.originalDriver, driver);
  }
});

const sourceMutations = {
  missingFactory: (f) => { delete f.plan.frozen_sources[factory]; },
  wrongPlanHash: (f) => { f.plan.frozen_sources[factory] = hash(read(factory)); },
  wrongFactoryPath: (f) => { f.spec.frozen_factory.file = driver; },
  wrongDriverHash: (f) => { f.spec.replay_sha256 = '0'.repeat(64); },
};
for (const [name, mutate] of Object.entries(sourceMutations)) test(`recorded source identity rejects ${name}`, () => {
  const f = historicalSourceFixture(); mutate(f);
  assert.throws(() => evaluate(f));
});

test('raw SDK metrics outside scorecard priorities are still checked', () => {
  const f = fixture(), row = f.document.results.find((r) => r.execution.case.name === names[0] && r.execution.replicate === 0);
  const nonPriority = row.metrics.find((m) => m.id === 'request.0.decode_tps');
  assert.ok(nonPriority && !priority.includes(nonPriority.id));
  nonPriority.value++;
  assert.throws(() => evaluate(f));
});

for (const cap of [8, 32, 64]) test(`three-arm ${cap} cap, recorded cases and original owner/TCP evidence`, () => {
  const f = fixture(cap), before = structuredClone(f), [view] = evaluate(f);
  assert.deepEqual(f, before);
  assert.equal(view.rows.length, 3); assert.equal(view.identity.outputs, cap); assert.equal(view.identity.cap, cap);
  assert.deepEqual(view.rows[2].experiment, view.rows[2].recordedCase.target.parameters.model.experiment);
  assert.equal(view.rows[2].sourceLock, f.plan.source_lock_digest);
  assert.equal(view.rows[2].metrics.networkPerToken, median(measured(f, names[2], 'network.all_link_stream_bytes')) / 1e6 / cap);
  for (const row of view.rows) {
    assert.equal(row.sampleCount, 3); assert.equal(row.replay.callable, 'pllm.metrics.BenchmarkCase.from_spec');
    assert.equal(row.metrics.baseNetwork, null); assert.equal(row.metrics.tokenNetwork, null); assert.equal(row.metrics.wire, null);
    assert.equal(row.clientMemory.maxPeakBytes, Math.max(...measured(f, row.id, 'process.peak_rss')));
  }
});

for (const output of [1, 7, 31]) test(`natural EOS: ${output} emitted, final EOS selection separate, unused rows charged`, () => {
  const f = fixture(32, output, 20), [view] = evaluate(f), row = view.rows[2];
  assert.equal(view.identity.outputs, output); assert.equal(view.identity.cap, 32);
  assert.deepEqual(view.outputWorkload, { emittedTokens: output, outputCap: 32, sampledSelections: output + 1,
    executedDecodeSteps: output, terminatedBeforeCap: true });
  assert.equal(row.executedWork[0].prepared_stage_rows_burned, 20);
  assert.equal(row.metrics.networkPerToken, median(measured(f, names[2], 'network.all_link_stream_bytes')) / 1e6 / output);
  assert.equal(row.metrics.requestTps, median(f.document.results.filter((r) => r.execution.case.name === names[2])
    .map((r) => output / r.execution.details.report.runs[0].durations.full_seconds)));
  if (output === 1) { assert.equal(row.metrics.decodeTps, null); assert.deepEqual(leaders(view.rows, metrics.find((m) => m.id === 'decodeTps')), []); }
});

test('natural EOS also conserves issued-but-unreserved discarded rows', () => {
  const f = fixture(64, 7, 20, 5), [view] = evaluate(f);
  assert.equal(view.rows[2].executedWork[0].prepared_stage_rows_discarded, 5);
  assert.equal(view.outputWorkload.outputCap, 64);
});

test('locally conserved EOS inventory still must match between boundary arms', () => {
  const f = fixture(32, 7, 20), r = boundary(f), report = r.execution.details.report;
  report.runs[0].privacy.prepared_stage_rows_claimed--;
  report.runs[0].privacy.prepared_stage_rows_burned++;
  report.prepared_material_accounting.counts.claimed--;
  report.prepared_material_accounting.counts.burned++;
  assert.throws(() => evaluate(f), /fixed boundary-arm work/);
});

test('server_ns stage-byte variation stays charged, independently reconciled, and bounded', () => {
  const f = fixture(32, 7, 20), row = boundary(f), report = row.execution.details.report;
  const p = report.runs[0].privacy, ledger = report.topology_accounting.runs[0];
  p.inference_download_bytes += 2;
  ledger.body_bytes_by_edge.find((e) => e.source === 'inference' && e.destination === 'client' && e.phase === 'online').serialized_body_bytes += 2;
  for (const field of ['all_link_serialized_body_bytes', 'client_serialized_body_bytes',
    'online_all_link_serialized_body_bytes', 'online_client_serialized_body_bytes']) ledger[field] += 2;
  const stage = report.topology_accounting.stages.runs[0];
  Object.values(stage.body_bytes_by_stage_and_edge)[0]['inference->client'] += 2;
  stage.measured_body_bytes_by_edge['inference->client'] += 2;
  stage.expected_stage_body_bytes_by_edge['inference->client'] += 2;
  const wan = report.native_network_accounting.samples.runs[0].after.wan_emulation;
  wan.directed_stream_bytes['inference->client'] += 2; wan.total_stream_bytes += 2; wan.client_stream_bytes += 2;
  wan.parties.inference.upload.admitted_bytes += 2; wan.parties.client.download.admitted_bytes += 2;
  for (const id of ['network.covered_body_bytes', 'network.all_link_stream_bytes']) {
    row.metrics.find((m) => m.id === id).value += 2;
  }
  assert.equal(evaluate(f)[0].rows.length, 3);
  Object.values(stage.body_bytes_by_stage_and_edge)[0]['inference->client'] -= 2;
  assert.throws(() => evaluate(f), /stage/); // No aggregate-only metadata excuse.
});

test('whole-worker maximum, not median or child peak, controls Low eligibility', () => {
  const f = fixture(), r = arm(f, names[2]).sort((a, b) => metric(a, 'process.peak_rss') - metric(b, 'process.peak_rss')).at(-1),
    m = r.metrics.find((m) => m.id === 'process.peak_rss');
  m.value = 300 * 2 ** 20;
  const [view] = evaluate(f);
  assert.equal(view.rows[2].clientMemory.maxPeakBytes, m.value);
  assert.equal(view.rows[2].observedTiers.low, false);
  assert.equal(memoryBudgetRows(view.rows, 256 * 2 ** 20).rows.length, 2);
});

test('exact report and plan bytes cannot be substituted', () => {
  const f = fixture();
  for (const file of [f.spec.report, f.spec.plan]) {
    assert.throws(() => evaluate(f, (path) => path === file ? Buffer.from('{}') : null));
  }
});

const mutations = {
  missing: (f) => f.document.results.pop(),
  duplicate: (f) => { boundary(f).execution.replicate = 0; },
  cohort: (f) => { boundary(f).execution.cohort = '0'.repeat(64); },
  suiteDigest: (f) => { boundary(f).execution.suite_digest = '0'.repeat(64); },
  caseDigest: (f) => { boundary(f).execution.case_digest = '0'.repeat(64); },
  targetDigest: (f) => { boundary(f).configuration_digest = '0'.repeat(64); },
  build: (f) => { boundary(f).execution.build.digest = '0'.repeat(64); },
  buildAttributes: (f) => { boundary(f).execution.build.attributes.version = 'different'; },
  planSuite: (f) => { f.plan.suite.sampling.processes = 4; },
  frozenSource: (f) => { f.plan.frozen_sources[factory] = '0'.repeat(64); },
  sourceLock: (f) => { f.plan.source_lock_digest = '0'.repeat(64); },
  bounds: (f) => { boundary(f).execution.case.target.parameters.model.experiment.budget.max_new_tokens = 64; },
  state: (f) => { boundary(f).execution.details.response_state_audit.bindings[0].selections[0].logits_and_active_kv = '0'.repeat(64); },
  position: (f) => { boundary(f).execution.details.response_state_audit.bindings[0].selections[0].position++; },
  history: (f) => { boundary(f).execution.details.response_state_audit.bindings[0].selections[0].selected_token = '0'.repeat(64); },
  rng: (f) => { boundary(f).execution.details.response_state_audit.bindings[0].selections[0].rng_after = '0'.repeat(64); },
  sampler: (f) => { boundary(f).execution.details.report.configuration.sampling = { mode: 'greedy' }; },
  environment: (f) => { boundary(f).environment.digest = '0'.repeat(64); },
  numeric: (f) => { boundary(f).execution.comparison.numeric_digest = '0'.repeat(64); },
  measurement: (f) => { boundary(f).execution.comparison.measurement_digest = '0'.repeat(64); },
  oracle: (f) => { boundary(f).execution.oracle.checked_values--; },
  admission: (f) => { boundary(f).execution.details.topology_admission.admitted = false; },
  reportCheck: (f) => { delete boundary(f).execution.details.report.checks.no_plaintext_token_ids_sent; },
  swap: (f) => { boundary(f).execution.details.report.memory_guard.maximum_host_swap_growth_bytes = 1; },
  owner: (f) => { boundary(f).execution.details.response_state_audit.client_memory_owners = ['sdk']; },
  metricContract: (f) => { boundary(f).metrics.find((m) => m.id === 'response.ttft').window = 'including_setup'; },
  denominator: (f) => { boundary(f).metrics.find((m) => m.id === 'response.decode_tps').denominator.value = 32; },
  rawBody: (f) => { boundary(f).execution.details.report.runs[0].privacy.correction_push_bytes++; },
  cachedBody: (f) => { const r = boundary(f); r.execution.details.report.topology_accounting.runs[0].all_link_serialized_body_bytes--;
    r.metrics.find((m) => m.id === 'network.covered_body_bytes').value--; },
  rawStartup: (f) => { delete boundary(f).execution.details.report.topology_accounting.startup.traffic_attribution.audit_counters['role_link.boundary_a.setup_upload_bytes']; },
  tcp: (f) => { boundary(f).execution.details.report.native_network_accounting.samples.runs[0].after.wan_emulation.directed_stream_bytes['inference->client'] = 0; },
  wanRate: (f) => { boundary(f).execution.details.report.native_network_accounting.samples.runs[0].after.wan_emulation.parties.client.upload.bytes_per_second = 1e9; },
  stage: (f) => { const stage = boundary(f).execution.details.report.topology_accounting.stages.runs[0];
    Object.values(stage.body_bytes_by_stage_and_edge)[0]['inference->client']++; },
  material: (f) => { boundary(f).execution.details.report.prepared_material_accounting.counts.claimed--; },
  rows: (f) => { boundary(f).execution.details.report.runs[0].privacy.prepared_stage_rows_burned++; },
  rawTiming: (f) => { boundary(f).execution.details.report.runs[0].durations.generation_seconds /= 2; },
  sampleMirror: (f) => { boundary(f).samples[0].duration_seconds++; },
  requestDecodeAlias: (f) => { boundary(f).metrics.find((m) => m.id === 'request.0.decode_tps').value = 123456789; },
  bothDecodeAliases: (f) => { for (const r of f.document.results.filter((r) => r.execution.case.name === names[2])) {
    for (const m of r.metrics) if (['response.decode_tps', 'request.0.decode_tps'].includes(m.id)) m.value = 123456789;
  } },
  allTtftWindows: (f) => { for (const r of f.document.results) for (const m of r.metrics) {
    if (['response.ttft', 'request.0.ttft'].includes(m.id)) m.window = 'after_first_output';
  } },
};
for (const [name, mutate] of Object.entries(mutations)) test(`reject rehashed negative control: ${name}`, () => {
  const f = fixture(32, 7, 20); mutate(f); assert.throws(() => evaluate(f));
});

test('zero-output telemetry cannot become a scorecard win', () => {
  const f = fixture(32, 1, 20);
  for (const r of f.document.results) r.execution.details.report.runs[0].tokens.output_tokens = 0;
  assert.throws(() => evaluate(f));
});

test('one-output request alias cannot claim measured zero instead of unavailable', () => {
  const f = fixture(32, 1, 20);
  for (const row of f.document.results) {
    Object.assign(row.metrics.find((m) => m.id === 'request.0.decode_tps'),
      { value: 0, origin: 'measured', sample_count: 1, unavailable_reason: null });
  }
  assert.throws(() => evaluate(f));
});
