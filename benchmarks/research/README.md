# Research scorecard configurations

These Python factories return ordinary PLLM `Experiment` objects. Run compared
factories together so the benchmark assigns a shared private cohort salt.

The exact commands, metrics and cost boundaries are documented in
[`docs/content/docs/research/scorecard.mdx`](../../docs/content/docs/research/scorecard.mdx).

| File | Execution scope |
| --- | --- |
| `baseline.py` | Pinned Qwen2.5-0.5B prepared W8A8 control |
| `sota.py` | Exact prepared stack; no assumed public or reusable private prefix |
| `public_prefix.py` | Same stack with a trusted 96-token public-prefix capsule |
| `slalom_baseline.py` | 32+1-token control for verified-adaptation admission |
| `slalom.py` | Slalom-derived trusted-client Freivalds adaptation; current attempt memory-blocked |
| `curl_reference.py` | Bounded native component probe; not a decoder Experiment |
| `combinations.py` | Declared CPU/Metal, placement, protocol, delivery and preparation search axes |
| `search.py` | SDK `BeamSearch` + `benchmark_search`; retains evidence, rejections and exact Python factories |
| `confirm.py` | SDK-selected throughput/byte finalists, saved factories and one fresh matched baseline cohort |

`PLLM_RESEARCH_ARTIFACTS` points to the explicit output directory of
`scripts/build_incremental_sdk_experiments.py`. Public artifact publication and
distribution have their own cost boundary. Generated artifacts belong outside
version control; report JSON and these configurations are retained.

SOTA is selected through matched measurements of compatible SDK combinations.
The scorecard chooses leaders separately per metric and matched cohort. The
`sota.py` filename retains the earlier exact-stack recipe; the measured search
can select different configurations. Search winners are exploratory until a
fresh matched baseline/finalist confirmation. Original-paper performance is
never substituted for a PLLM measurement.

## Bounded subprocess results in supervised campaigns

A campaign that already owns an `ExecutionResourceScope` can launch a frozen
CLI directly with `scope.launch(subprocess.Popen, argv, cwd=..., env=...,
result_limit=8192, stderr_limit=8192)`. Collect with
`scope.collect_bounded_result(child, timeout=scope.remaining(deadline),
allowed_exit_codes=(0, 1))`. The result is `(waited_status, stdout, stderr)`,
private bytes after both pipes reach EOF, the process is waited, and owned
processes and pipes retire. The default without `stderr_limit` still returns
only stdout bytes and requires exit zero. An admitted exit is a transport
result; the campaign still has to validate what that status permits.

For the frozen FuseFSS Section B payload, use a separately verified campaign
runtime containing this collector; leave the pinned child interpreter, wheel,
fixtures, argv and sanitized environment intact. Establish one absolute
600-second deadline and start the scope before creating the bootstrap. Require 5 GiB
launch / 1 GiB ongoing availability, normal pressure, 8 GiB sampled aggregate
RSS at 100 ms, and flat swap used and Darwin Swapouts. Use the same deadline
through private validation, a fresh enforcing final observation, monitor join,
and scope handoff. A deadline or policy failure vetoes acceptance; retain the
existing bounded retirement path even when work time expires.

For exit 0 require exactly one complete LF-terminated stdout record matching
the frozen digest-free scalar success schema and empty stderr. For exit 1
require empty stdout and one complete LF-terminated stderr record matching
the frozen refusal schema or exact generic refusal. Reject incomplete lines,
mixed streams and any status/schema mismatch. Stage only the validated
outcome in the campaign's result action; release it after `finish` and the
scope's success handoff. Report source-only agreement or refusal, with
execution admission and qualification eligibility both false.

**Disk:** the resource policy does not measure disk. Check 7,110,437,712 free
bytes on the owned scratch directory at preflight and again immediately
before direct launch. The campaign's snapshot callback checks the same
device/inode/owner/mode and the 2 GiB floor on every sample, including the
final sample. Check empty scratch after exit. Space is observed, not reserved
by this collector.

**Descendants:** the scope owns the exact direct bootstrap handle and sampled
descendant identities. The frozen bootstrap/controller own their own direct
children and settle those scopes before publishing a record. The scope starts
before launch, but interpreter startup precedes birth capture and first child
RSS. Periodic sampling cannot prove lossless accounting of short-lived or unseen
reparented descendants, instantaneous RSS, or whole-tree retirement after an
unacknowledged hard failure. Withhold the result if custody is uncertain.
