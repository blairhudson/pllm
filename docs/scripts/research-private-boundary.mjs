/** Hash-bound original SDK evidence plus its reproducible, read-only validation. */
import { createHash } from 'node:crypto';
import { isDeepStrictEqual } from 'node:util';
import { clientMemoryEvidence } from './research-memory.mjs';
import { canonical } from './research-private-boundary-tiers.mjs';

const hash = (bytes) => createHash('sha256').update(bytes).digest('hex');
const digest = (value) => /^[a-f0-9]{64}$/.test(value ?? '');
const check = (condition, message) => { if (!condition) throw new Error(message); };
const median = (values) => {
  check(values.length > 0 && values.every((value) => Number.isFinite(value) && value >= 0), 'Invalid boundary observation');
  const sorted = [...values].sort((a, b) => a - b), mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};

export function privateBoundaryCohorts(spec, document, read, helpers) {
  const controlRaw = read(spec.control);
  check(hash(controlRaw) === spec.control_sha256, 'Private-boundary control source changed');
  const control = JSON.parse(controlRaw);
  check(document.schema === 'pllm.private_boundary_sdk_benchmark.v1' &&
    document.scope === 'matched-sdk-response' && spec.evidenceTier === 'screen' &&
    document.complete === true && document.tiny === false && document.source_case === 'source-present' &&
    document.wan_requested === true && Number.isInteger(document.replicates) && document.replicates >= 3 &&
    document.planned_cells === 2 * document.replicates && document.results.length === document.planned_cells &&
    document.swap.maximum_growth_bytes === 0 && document.verification.complete === true &&
    document.verification.exact_full_state_parity === true && document.verification.checked_responses === document.planned_cells &&
    [document.cohort_commitment, document.source_lock_digest, document.build.expected_digest].every(digest),
  'Incomplete or changed boundary cohort');
  check(document.driver_implementation['benchmark_private_boundary.py'] === spec.replay_sha256,
    'Original boundary measurement driver missing');
  for (const [file, expected] of Object.entries(document.driver_implementation)) {
    check(hash(read(`scripts/${file}`)) === expected, 'Original boundary measurement driver changed');
  }
  const first = document.results[0], response = first.client.responses[0], inputTokens = response.input_tokens;
  check(Number.isInteger(inputTokens) && inputTokens > 0 && inputTokens <= 4089 &&
    response.trajectory.length === 8 && [response.body_fingerprint, response.state.output, first.wan.conditions_digest].every(digest),
  'Invalid boundary workload identity');
  for (const cell of document.results) {
    const observed = cell.client.responses[0];
    check(cell.source_lock_digest === document.source_lock_digest && cell.input_tokens === inputTokens &&
      cell.client.responses.length === 1 && observed.input_tokens === inputTokens &&
      observed.status === 'incomplete' && observed.output_tokens === 8 &&
      observed.body_fingerprint === response.body_fingerprint && isDeepStrictEqual(observed.state, response.state) &&
      isDeepStrictEqual(observed.trajectory, response.trajectory) &&
      helpers.checkedWan(cell.wan).conditions_digest === first.wan.conditions_digest, 'Boundary identity or full-state parity changed');
  }
  const rows = ['baseline', 'coupled'].map((variant) => {
    const samples = document.results.filter((cell) => cell.variant === variant);
    check(isDeepStrictEqual(samples.map((cell) => cell.replicate).sort((a, b) => a - b),
      Array.from({ length: document.replicates }, (_, i) => i)),
    'Missing boundary replicate');
    const experiment = structuredClone(control), pipeline = experiment.pipeline;
    experiment.budget = { requests: 1, max_input_tokens: inputTokens, max_new_tokens: 8 };
    if (variant === 'coupled') {
      pipeline.components.boundary = { component: 'pllm/private-lookup-full-head/v1', params: {} };
      pipeline.components.topology = { component: 'pllm/prepared-body-two-online-boundary/v1', params: {} };
    }
    const admission = document.memory_admission[`${inputTokens}/${variant}`], { topology } = admission;
    check(admission.admitted === true && topology.admitted === true && topology.selected_backend === 'native' &&
      topology.enforced_wan === true && topology.estimate.max_input_tokens === inputTokens && topology.estimate.max_output_tokens === 8 &&
      topology.estimate.pipeline_digest === hash('pllm.pipeline.v2\0' + canonical(pipeline)),
    'Boundary recipe differs from original admission');
    const from = (select) => median(samples.map(select));
    const measured = {
      request_seconds: from((cell) => cell.client.responses[0].request_seconds),
      first_text_seconds: from((cell) => cell.client.responses[0].first_text_seconds),
      text_delta_decode_tps: from((cell) => cell.client.responses[0].decode_tps),
      complete_case_seconds: from((cell) => cell.complete_case_seconds),
      client_request_cpu_seconds: from((cell) => cell.client.responses[0].client_request_cpu_seconds),
      client_lifetime_cpu_seconds: from((cell) => cell.client.client_lifetime_cpu_seconds),
      aggregate_cleanup_cpu_seconds: from((cell) => cell.aggregate_cleanup_cpu_seconds),
      preparation_birth_cpu_seconds: from((cell) => cell.provider_birth_cpu_seconds.preparation),
      client_subprocess_peak_rss_bytes: from((cell) => cell.client.client_peak_rss_bytes),
      preparation_sampled_peak_rss_bytes: from((cell) => cell.provider_sampled_peak_rss_bytes.preparation),
      inference_sampled_peak_rss_bytes: from((cell) => cell.provider_sampled_peak_rss_bytes.inference),
      provider_sampled_peak_rss_bytes: from((cell) => Math.max(...Object.values(cell.provider_sampled_peak_rss_bytes))),
      all_link_tcp_stream_bytes: from((cell) => cell.wan.total_stream_bytes),
      client_tcp_stream_bytes: from((cell) => cell.wan.client_stream_bytes),
      covered_body_bytes: from((cell) => cell.client.ledger.all_link_serialized_body_bytes),
      online_body_bytes: from((cell) => cell.client.ledger.online_all_link_serialized_body_bytes),
      bundle_delivery_bytes: from((cell) => cell.client.audit.bundle_network_bytes),
    };
    const maximum = Math.max(...samples.map((cell) => cell.client.client_peak_rss_bytes));
    check(document.verification.maximum_client_rss_by_variant_bytes[variant] === maximum, 'Boundary subprocess peak changed');
    const values = { ...Object.fromEntries(helpers.metrics.map(({ id }) => [id, null])),
      full: measured.request_seconds, ttft: measured.first_text_seconds, decodeTps: measured.text_delta_decode_tps,
      requestTps: from((cell) => 8 / cell.client.responses[0].request_seconds),
      aggregateCpu: measured.aggregate_cleanup_cpu_seconds, clientCpu: measured.client_lifetime_cpu_seconds,
      preparationCpu: measured.preparation_birth_cpu_seconds, clientPeak: measured.client_subprocess_peak_rss_bytes / 1e6,
      preparationPeak: measured.preparation_sampled_peak_rss_bytes / 1e6, inferencePeak: measured.inference_sampled_peak_rss_bytes / 1e6,
      providerPeak: measured.provider_sampled_peak_rss_bytes / 1e6,
      covered: measured.covered_body_bytes / 1e6 / 8, online: measured.online_body_bytes / 1e6 / 8,
      totalNetwork: measured.all_link_tcp_stream_bytes / 1e6, clientNetwork: measured.client_tcp_stream_bytes / 1e6,
      networkPerToken: measured.all_link_tcp_stream_bytes / 1e6 / 8 };
    const roles = Object.keys(samples[0].wan.role_parties);
    return { id: variant, label: variant === 'baseline' ? 'Local tied boundary control' : 'Private lookup + full head',
      file: spec.frozen_factory.file, fileSha256: spec.frozen_factory.sha256,
      configurationDigest: hash('pllm.configuration.v1\0' + canonical(experiment)),
      sourceLock: document.source_lock_digest, pipeline, experiment,
      reference: variant === 'baseline' ? 'prepared' : null, paper: null, publicPrefixTokens: 0,
      placement: helpers.executionPlacement(pipeline, roles), metrics: values, sampleCount: samples.length,
      // The measured subprocess peak omits a separate client-owned relay/parent.
      clientMemory: clientMemoryEvidence(samples.map(() => null), 'whole_client_unknown_parent_relay_excluded'),
      observedClientSubprocessPeakBytes: maximum,
      provenance: { report: spec.report, reportSha256: spec.sha256, plan: null, planSha256: null },
      buildDigest: document.build.expected_digest, frozenSources: document.driver_implementation,
      replay: { originalDriver: spec.replay_file, originalDriverSha256: spec.replay_sha256,
        source: spec.report.split('/').at(-1).replace(/\.json$/, ''), case: variant,
        callable: 'recorded_contract', requiresOriginalBuildAndLifecycle: true },
      scopedTimings: { completeCellSeconds: measured.complete_case_seconds,
        clientRequestCpuSeconds: measured.client_request_cpu_seconds } };
  });
  const pipeline = rows[0].pipeline;
  return [{ ...spec, baseline: 'baseline', model: pipeline.model.source,
    identity: { model: pipeline.model.source, source: pipeline.model, body: response.body_fingerprint,
      prompt: document.cohort_commitment, quantization: pipeline.components.quantization,
      inputs: inputTokens, outputs: 8, cap: 8, warm: false, output: response.state.output,
      nonlinear: null, state: null, verification: null, sampling: document.sampler_fixture,
      backend: 'native', wan: first.wan.conditions_digest, links: null, wanBackend: 'native-shared-tcp-pacer', clientIsolation: true },
    measurement: { requestScope: 'single cold request', phase: 'cold', sampleCount: document.replicates,
      clientRssLabel: 'Client subprocess RAM · relay excluded', clientCpuLabel: 'Client child CPU · lifetime',
      preparationCpuLabel: 'Prep CPU · birth to client exit',
      metricLabels: { ttft: 'First text · setup included', decodeTps: 'Decode · N−1 text events',
        aggregateCpu: 'Aggregate CPU · startup through cleanup',
        preparationPeak: 'Prep RAM · post-startup samples', inferencePeak: 'Inference RAM · post-startup samples',
        providerPeak: 'Provider RAM · post-startup samples' },
      cpu: 'Aggregate CPU includes parent/relay and all reaped children through cleanup; client CPU is child-only',
      rss: 'Client subprocess lifetime peak excludes parent/relay; whole-client RAM tiers and aggregate RSS remain unknown; provider samples exclude startup peaks',
      timing: 'Request first text includes setup; eight text events match eight authoritative outputs; full logits/KV audit is charged equally',
      traffic: 'Source-present complete-cell TCP streams; checkpoint/tokenizer distribution and physical wire unknown' }, rows }];
}
