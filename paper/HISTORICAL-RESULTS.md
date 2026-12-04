# Verified historical publication tables

Historical benchmark summary;
`--write` regenerates the evidence JSON and this Markdown only; both modes validate the manuscript table strings.
`--check` independently rereads the original reports, plans, source pins, and strict evidence adapters.
These are retained historical cohorts, not a new publication campaign. Cohorts are never pooled.

Each row has three fresh clients. Traffic is decimal MB of measured all-link TCP streams;
RSS is the **largest complete-client lifetime peak**, in binary MiB. Other entries are medians.
Request latency excludes provider startup; complete-target latency charges startup and cleanup.
Aggregate cold CPU sums every role through the first response; CPU after that response, including cleanup, is excluded.
Provider RSS retains raw integer-byte samples per role and per-replicate maxima, plus separate median and maximum statistics.
Provider peaks are request-window samples, not lifetime high-water marks or simultaneous aggregate RSS.
Native shared 100/40 Mbps pacing is local emulation, with source/tokenizer delivery excluded.
The coupled method has two additional workers and a different non-collusion contract.
Missing provider peaks remain unknown; these records cannot establish equal aggregate resources.

Normative Low sensitivity grid: 192/224/256/288/320 MiB,
from `paper/comparison-contract.v1.json` (SHA-256 `5a84ba3d094948ca9ba9944076cd0c8e5486d456e3c5d99ce25cf895d27610b6`).
The 128/384 MiB rows are additional diagnostics. Medium/High normative grids are retained in JSON;
their near-ceiling coverage is absent in these cohorts. Eligibility at those thresholds is only inherited from the same low-memory executions.

## qwen25-private-boundary-tiers-150-8

Original evidence tier: **confirmation**. Checked logit/KV values: 210,247,680.
Source: `docs/evidence/private-boundary-tiers-qwen25-2026-10-06.json`; SHA-256 `0bc6061e24f41fdd12ae60c67c9e313ad8551fbefdb36e92bceadfd88e12e1ca`.

| Recipe | TCP MB | Request s | Online TTFT s | Decode tok/s | Max client MiB | Complete target s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| maintained | 478.65 | 106.64 | 40.91 | 3.79 | 213.44 | 126.35 |
| tiling | 478.65 | 108.49 | 42.64 | 3.79 | 189.59 | 127.98 |
| digit8 | 478.65 | 104.03 | 40.91 | 3.78 | 224.30 | 123.41 |
| tiling-digit8 | 478.65 | 106.44 | 42.54 | 3.76 | 185.56 | 125.89 |
| tiling-digit8-placement | 458.78 | 107.10 | 39.08 | 4.39 | 189.56 | 126.20 |
| digit8-placement | 458.78 | 105.97 | 37.38 | 4.39 | 226.50 | 125.37 |
| serial-digit8 | 478.65 | 108.75 | 40.98 | 3.79 | 226.89 | 128.28 |
| coupled-boundary | 367.35 | 82.95 | 46.82 | 1.92 | 210.22 | 109.98 |

| Recipe | Client CPU s | Preparation CPU s | Preparation peak MiB | Aggregate cold CPU s |
| --- | ---: | ---: | ---: | ---: |
| maintained | 19.69 | 14.90 | 203.70 | 57.97 |
| tiling | 20.12 | 14.99 | 205.50 | 58.55 |
| digit8 | 19.61 | 11.19 | 205.27 | 54.51 |
| tiling-digit8 | 20.02 | 11.25 | 216.34 | 54.67 |
| tiling-digit8-placement | 20.63 | 10.65 | 204.84 | 53.81 |
| digit8-placement | 20.27 | 10.70 | 210.55 | 53.84 |
| serial-digit8 | 19.75 | 11.14 | 186.41 | 54.27 |
| coupled-boundary | 19.13 | 14.85 | 205.80 | 61.87 |

| RSS ceiling (MiB) | Eligible recipes |
| ---: | --- |
| 128 | none |
| 192 | tiling, tiling-digit8, tiling-digit8-placement |
| 224 | maintained, tiling, tiling-digit8, tiling-digit8-placement, coupled-boundary |
| 256 | maintained, tiling, digit8, tiling-digit8, tiling-digit8-placement, digit8-placement, serial-digit8, coupled-boundary |
| 288 | maintained, tiling, digit8, tiling-digit8, tiling-digit8-placement, digit8-placement, serial-digit8, coupled-boundary |
| 320 | maintained, tiling, digit8, tiling-digit8, tiling-digit8-placement, digit8-placement, serial-digit8, coupled-boundary |
| 384 | maintained, tiling, digit8, tiling-digit8, tiling-digit8-placement, digit8-placement, serial-digit8, coupled-boundary |

Threshold sensitivity only reclassifies measured peaks; it does not rerun execution or admission.
All accepted clients observed zero swap growth. Raw replicate observations, measurement
contracts, build/configuration digests, and within-cohort paired changes remain in
`artifacts/historical-results-v1.json`. Three replicates do not establish workload breadth.

## qwen25-private-boundary-decode-confirmation-150-8

Original evidence tier: **confirmation**. Checked logit/KV values: 78,842,880.
Source: `docs/evidence/private-boundary-decode-confirmation-150x8.json`; SHA-256 `333b652c4f09aff213012ecff083f40471c8f6a2418ab053eb29fb968d724c34`.

| Recipe | TCP MB | Request s | Online TTFT s | Decode tok/s | Max client MiB | Complete target s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| maintained | 478.65 | 98.96 | 38.78 | 4.92 | 234.20 | 110.19 |
| coupled-serial-u32 | 367.35 | 76.15 | 42.03 | 2.17 | 227.47 | 91.13 |
| coupled-parallel-uniform_residues | 365.22 | 75.03 | 41.88 | 3.31 | 224.13 | 89.69 |

| Recipe | Client CPU s | Preparation CPU s | Preparation peak MiB | Aggregate cold CPU s |
| --- | ---: | ---: | ---: | ---: |
| maintained | 14.54 | 8.83 | 201.98 | 38.45 |
| coupled-serial-u32 | 12.47 | 8.80 | 205.58 | 38.11 |
| coupled-parallel-uniform_residues | 12.46 | 8.55 | 202.73 | 37.69 |

| RSS ceiling (MiB) | Eligible recipes |
| ---: | --- |
| 128 | none |
| 192 | none |
| 224 | none |
| 256 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |
| 288 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |
| 320 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |
| 384 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |

Threshold sensitivity only reclassifies measured peaks; it does not rerun execution or admission.
All accepted clients observed zero swap growth. Raw replicate observations, measurement
contracts, build/configuration digests, and within-cohort paired changes remain in
`artifacts/historical-results-v1.json`. Three replicates do not establish workload breadth.

## qwen25-private-boundary-decode-long-output-150-32

Original evidence tier: **screen**. Checked logit/KV values: 336,605,184.
Source: `docs/evidence/private-boundary-decode-confirmation-150x32.json`; SHA-256 `552f552ca376c85f0135558a83c7ab0d300dad874aedd9c57eb01cb57e9cc1d6`.

| Recipe | TCP MB | Request s | Online TTFT s | Decode tok/s | Max client MiB | Complete target s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| maintained | 536.30 | 106.50 | 39.07 | 4.94 | 218.81 | 117.42 |
| coupled-serial-u32 | 454.46 | 89.56 | 41.96 | 2.16 | 229.66 | 104.49 |
| coupled-parallel-uniform_residues | 445.96 | 84.32 | 41.79 | 3.32 | 230.69 | 99.21 |

| Recipe | Client CPU s | Preparation CPU s | Preparation peak MiB | Aggregate cold CPU s |
| --- | ---: | ---: | ---: | ---: |
| maintained | 17.15 | 8.52 | 205.27 | 42.69 |
| coupled-serial-u32 | 14.33 | 8.58 | 210.83 | 42.25 |
| coupled-parallel-uniform_residues | 13.75 | 8.41 | 207.00 | 41.17 |

| RSS ceiling (MiB) | Eligible recipes |
| ---: | --- |
| 128 | none |
| 192 | none |
| 224 | maintained |
| 256 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |
| 288 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |
| 320 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |
| 384 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |

Threshold sensitivity only reclassifies measured peaks; it does not rerun execution or admission.
All accepted clients observed zero swap growth. Raw replicate observations, measurement
contracts, build/configuration digests, and within-cohort paired changes remain in
`artifacts/historical-results-v1.json`. Three replicates do not establish workload breadth.

## qwen25-private-boundary-decode-long-output-150-64

Original evidence tier: **screen**. Checked logit/KV values: 729,833,472.
Source: `docs/evidence/private-boundary-decode-confirmation-150x64.json`; SHA-256 `5b890072a678acf41907eae2bf64af5ea6709c434932c7d17a2a96ba7641bef2`.

| Recipe | TCP MB | Request s | Online TTFT s | Decode tok/s | Max client MiB | Complete target s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| maintained | 613.15 | 124.07 | 38.78 | 4.80 | 235.11 | 135.14 |
| coupled-serial-u32 | 570.62 | 115.77 | 42.31 | 2.13 | 220.72 | 131.99 |
| coupled-parallel-uniform_residues | 553.61 | 105.28 | 41.96 | 3.26 | 230.56 | 120.19 |

| Recipe | Client CPU s | Preparation CPU s | Preparation peak MiB | Aggregate cold CPU s |
| --- | ---: | ---: | ---: | ---: |
| maintained | 18.03 | 9.66 | 239.11 | 47.76 |
| coupled-serial-u32 | 16.70 | 10.15 | 235.34 | 50.76 |
| coupled-parallel-uniform_residues | 16.23 | 9.64 | 248.11 | 48.69 |

| RSS ceiling (MiB) | Eligible recipes |
| ---: | --- |
| 128 | none |
| 192 | none |
| 224 | coupled-serial-u32 |
| 256 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |
| 288 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |
| 320 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |
| 384 | maintained, coupled-serial-u32, coupled-parallel-uniform_residues |

Threshold sensitivity only reclassifies measured peaks; it does not rerun execution or admission.
All accepted clients observed zero swap growth. Raw replicate observations, measurement
contracts, build/configuration digests, and within-cohort paired changes remain in
`artifacts/historical-results-v1.json`. Three replicates do not establish workload breadth.

## Interpretation boundary

The 24-client cohort compares seven prepared incumbents with the original serial/u32 coupled method.
The later 150+8 confirmation compares only three selected finalists; 150+32 and 150+64 are separate screens.
Later timings do not replace earlier timings, and no configuration borrows another cohort's samples.
Observed Low eligibility does not establish conservative SDK admission, a causal RSS improvement,
representative quality, cryptographic review, independent operators, or contemporary external SOTA.
