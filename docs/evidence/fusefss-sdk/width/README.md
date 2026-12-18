# Checked-energy FuseFSS width quotes

The parallel RMS schedule cuts peer sends at every sampled width. At width
896 in the one-layer 4+2 control, sends fall **5,545 → 4,105 per holder**
(26.0%), all at RMS sites. The same change saves only **70,560 bytes** of
fresh dealer material across both holders and adds **889,620 mixed-work units**.
These are public native quotes; no roles ran, no keys were issued, and no
network or inference measurements were taken.

## Matched generated sweep

Both schedules use the same generated Qwen2-shaped source at each width:
one layer, vocabulary 3, intermediate width 2, zero weights except unit
RMS gains, and generated RoPE coefficients. The head geometry stays the same
between schedules at a given width. The existing native source importer
validates range and shape, then the SDK takes the joined-ARS result of the
descriptive schedule walk. The JSON preserves every arm's material (total
and by operator), packet bound, mixed work, records, peer bytes, operator
sends, triple pairs, and stop fields. Neither the full descriptions nor the
packet bounds are wire traces.

The pair census sums `Plan::resources().triples_per_party` once per priced
kernel, because each holder contributes one share per pair. Multiplying
by 40 bytes gives a gross seeded-material savings ceiling across both
holders, assuming every counted pair can use the format and before seed
or packet overhead. This is not a measurement of seeded material delivery.

| Width | 1+1 total sends / holder | 4+2 total sends / holder | 4+2 RMS-only sends / holder |
| ---: | ---: | ---: | ---: |
| 2 | 253 → 109 | 759 → 471 | 450 → 162 |
| 8 | 283 → 139 | 819 → 531 | 510 → 222 |
| 32 | 313 → 169 | 899 → 611 | 582 → 294 |
| 64 | 328 → 184 | 1,001 → 713 | 660 → 372 |
| 128 | 349 → 205 | 1,173 → 885 | 804 → 516 |
| 256 | 374 → 230 | 1,479 → 1,191 | 1,056 → 768 |
| 384 | 421 → 277 | 2,413 → 1,837 | 1,932 → 1,356 |
| 512 | 445 → 301 | 2,695 → 2,119 | 2,160 → 1,584 |
| 640 | 489 → 345 | 3,605 → 2,741 | 3,012 → 2,148 |
| 768 | 511 → 367 | 3,957 → 3,093 | 3,306 → 2,442 |
| 896 | 550 → 406 | 5,545 → 4,105 | 4,830 → 3,390 |

Each 4+2 selection prices five padded body rows. A single unsplit wave per
depth would give twice the 1+1 RMS count plus 24 sends for the additional
per-row validity folds across three RMS sites. Width 2 matches that
counterfactual in both schedules; width 32 already needs six more sends.
At width 896, 4+2 costs **10×** the 1+1 RMS count in both schedules: no
cross-row send savings remain. The additional sends expose batching splits
in aggregate. The SDK census does not identify the triggering repetition or
frontier constraint for each split.

All 44 descriptions completed under default limits with no cumulative material
refusal. Maximum quoted combined native reservation was 23,787,516 bytes
against 64 MiB. This covers the descriptive compiler ledger; it does not
qualify complete role, host, disk, or transport admission.

| Width-896 generated 4+2 resource | `tensor-v1` | `tensor-rms-v1` |
| --- | ---: | ---: |
| Fresh material bytes, both holders | 853,035,344 | 852,964,784 |
| Fresh material bytes at RMS sites, both holders | 644,557,920 | 644,487,360 |
| Material records / holder | 592,866 | 591,396 |
| Triple pairs | 474,646 | 473,176 |
| Gross seeded-material savings ceiling, bytes | 18,985,840 | 18,927,040 |
| Material packet bytes upper bound / holder | 510,243,544 | 510,031,864 |
| Peer-frame bytes, both holders | 137,554,616 | 137,191,256 |
| Cumulative mixed-work units | 8,353,094,712 | 8,353,984,332 |
| Combined native reservation bytes | 23,786,704 | 23,787,516 |

The gross seed savings ceiling is about **2.2% of fresh material** in each
width-896 one-layer arm. The two-layer control counts 821,914 and 819,464
pairs respectively. Neither control supplies a full-model triple census.

## Full Qwen2.5-0.5B config: four inputs, two selections

Native config preflight admits the source layout: **24 layers, hidden width
896, MLP width 4,864, 14 query heads, 2 KV heads, head dimension 64, vocabulary
151,936**, tied embeddings. It declares 290 tensors, 48 rotary tables,
3,952,262,144 Q12 value bytes, and 3,973,580,800 backing bytes per source
owner. No tensor bytes were read or generated for this geometry. The two
active prefixes contain 4 and 5 rows; both body walks use 5 padded rows.

The full joined-ARS schedule quote requires source tensors and source-bound
proofs. Both full-resource arms are unavailable here. The generated quote
helper refuses this geometry before import under its 32 MiB fixture limit;
this is separate from the unchanged SDK serving ceilings. No full-graph
mixed work, wire bytes, live reservation, triple count, or topology
admission is asserted.

The narrower transfer is the **RMS indexing delta** at 896 and the same
5+5 padded rows. Checked energy uses the same row gate and bounded scheduler
at all 49 RMS sites; affine constants can affect numeric admission, while
the row gate's operation structure is fixed. Two generated layers at width
896 and 4+2 reproduce the one-layer projection at five RMS sites exactly:
2,400 fewer sends per holder, 605,600 fewer peer-frame bytes, 117,600 fewer
material bytes, 352,800 fewer packet-bound bytes per holder, and 2,450
fewer material records per holder. The SDK derives both quotes from the
same generated source and checks matching width, padded rows, and epsilon
against the target config; RMS site counts come from native geometry.
Scale the matched one-layer three-site delta by 49/3. RMS-only sends project **78,890 → 55,370 per
holder** if the full graph reaches all RMS sites. The other resource figures
below are deltas, with no inferred whole-request totals.

| RMS-only projected reduction for 4+2 | Amount | Share of historical complete joined-ARS quote |
| --- | ---: | ---: |
| Peer sends / holder | 23,520 | unavailable |
| Peer-frame bytes, both holders | 5,934,880 | 0.098% |
| Fresh material bytes, both holders | 1,152,480 | 0.0035% |
| Material records / holder | 24,010 | 0.090% |
| Material packet upper bound bytes, both holders | 6,914,880 | 0.017% |

The denominator is the prior [pinned 4+2 joined-ARS quote][prior] at the
checked-ranges numeric profile, not a checked-energy baseline. These ratios
show scale only. Prior pricing found 33.105 GB of fresh material, 26.592 M
records per holder and a 61.193 GB full-topology disk requirement; disk
admission failed on that host with 44.126 GB available. The isolated RMS
delta does not establish a new admission result or a material-delivery
speedup. Whole-graph work cannot be obtained by scaling the generated
work delta because cache and source-owner charges depend on the full walk.

[prior]: ../../../research/fusefss-sdk-reference.md#paper-1-geometry-pinned-qwen-42-pricing

## Reproduce

With current Python sources and the tensor-RMS-capable native SDK installed:

```sh
env -u PYTHONPATH .venv/bin/python examples/benchmarks/client_light_width.py \
  --output docs/evidence/fusefss-sdk/width/quotes.json
env -u PYTHONPATH .venv/bin/python -m pytest -o pythonpath= -q tests/test_fss_public_quote.py
```
