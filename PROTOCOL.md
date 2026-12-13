# Stable Set: prospective approximate-oracle stopping study

No attention-estimation outcomes have been scored. Freeze this protocol and input-preparation code before native projection extraction; freeze model/activation/uniform hashes and runner/checker before scoring.

## Research question and boundaries

Does stopping when two increasing HNSW search widths return an identical priority set preserve attention quality while reducing actual index distance computations against one larger search? This is a stopping heuristic, not a certificate. The target paper already evaluates approximate indexes; this study extends its empirical work with per-query stability decisions, actual search-effort accounting and false-stability witnesses. It supplies no approximate-oracle theorem.

The complete24-page Attention via Black-Box Vector Search, arXiv2610.10135v2, was read including proofs and appendices. Its guarantees assume perfect top-inner-product access. The paper's own approximate-index experiments,128K GPU baseline and limited1M cohort remain distinct from this small CPU component study. The normalized priority-sampling ratio is not claimed unbiased just because its two sums are unbiased. Fixed-query guarantees do not certify a query-dependent stopping rule.

## Inputs

Public Apache2 Qwen/Qwen2.5-0.5B checkpoint060db6499f32faf8b98477b0a26969ef7d8b9987, native float32 CPU eval, no training or generation. Tokenize the pinned public-domain Alice/Sherlock bodies from the existing acquisition. Split into nonoverlapping2080-token chunks, rank by SHA256 of little-endian int64 token IDs and take four per book. Eight document clusters. The prior BERT approximation outputs are not used.

Forward each document prefix of1024+32 and2048+32 tokens independently, with teacher forcing. Extract after-RoPE Q/K and native V from layers0/23, query heads0/7, with the native GQA mapping to KV heads0/1. Query positions are prefix+[0,8,16,24]. Validate selected native attention outputs after output projection with a manual float32 calculation, tolerance2e−4 absolute. Save float32 projections; score in float64, with native FAISS geometry explicitly float32.

For each query, retain token0 and the final64 prefill tokens plus the teacher-forced continuation through that query as exact local attention. Approximate only positions1..prefix−65 (959/1983 nonlocal keys). Merge exact local mass and the estimated nonlocal numerator/denominator before normalizing. Future keys are excluded. No causal-cache eviction, whole-model generation, RULER score or128K–1M latency claim.

There are256 query contexts:8documents×2prefixes×2layers×2heads×4queries. Four independent preprocessing priority seeds and total returned-key budgets B∈{16,64,128} give3,072 matched sample cases. SoftmaxLift uses K=B−1 sample items and the Bth item as threshold; charge allB retrieved keys. Uniform u=1−rng.random(N) lies in(0,1]. SeedSequence([20261218,document ordinal,prefix,layer,head,seed]); reuse each index's uniforms across query positions and budgets, recording that dependence. Bootstrap by document, not by individual seed/query.

## Index and algorithms

Lift each nonlocal key to(K_i,−log u_i), query to(Q/√64,1). Apply the Xbox reduction to L2 by appending sqrt(rho²−norm²) to keys and0 to queries, rho=max key norm. Compute the transform in float64, then store/search float32. Native FAISS1.13.2 IndexHNSWFlat, M=8, efConstruction=80, deterministic seed20261218+index ordinal, one FAISS thread. Torch extraction runs in a separate process: importing Torch and FAISS together caused an OpenMP conflict during preflight. No duplicate-runtime override is permitted.

For budget B, search widths are L=max(16,B), M=max(64,2B), H=max(256,4B), all distinct in effective width. Recompute true lifted priorities for returned IDs and sort by priority, then lexicographic key ID. Compare the complete B-item sets, including the threshold item.

- Low, Mid and High controls use one search at the corresponding width.
- Stability candidate runs Low and Mid. If the returned sets match, stop with Mid; otherwise run High and return High.
- Matched-width control performs one search at ef=L+M for stable cases, or L+M+H otherwise. This matches nominal widths, not necessarily real work; actual distance counts are reported for both.
- FAISS Flat L2 on the same Xbox geometry supplies a native exact-index control. Float64 exhaustive priority order supplies a separate mathematical sampling reference; report any float32 geometry membership disagreement instead of hiding it.
- Exact top-B raw-score attention, half top-k plus uniform tail, and uniform sampling supply quality controls at the same B budget. These use explicit exhaustive/selected dot products and are not assigned an approximate-index speed claim.

For priority estimates, take the firstB−1 returned IDs and adjust each kernel weight to max(w_i,tau), where tau is the Bth returned priority. The ratio includes the exact local sum. Numerically subtract a common maximum of adjusted/local log weights, derived only from selected/local items, before exponentiating. The reference oracle recomputes the complete attention independently.

Top-k+uniform retrieves B/2 exact highest nonlocal raw weights and samples B/2 without replacement from their complement, multiplying tail weights by remaining_population/sample_size. Uniform samples B without replacement and uses N/B weights. Their deterministic seeds are derived from the frozen sample-case identity and do not depend on errors. No response-dependent tuning.

## Work and outcomes

Record each native HNSW call's returned IDs, configured ef and observed faiss.cvar.hnsw_stats.ndis after resetting the counter. Execute serially. Shared calls can be saved once and composed for the candidate, but charge every constituent call and allB returned keys per call, including repeats. This is measured search-distance work, not end-to-end wall time. Exact local computations are common to all methods and separately counted. Index construction is shared within a document/prefix/layer/head/priority seed; do not ignore it in any deployment claim. No hardware speedup inference from distance counts.

Primary: mean(candidate normalized L2 error−High normalized L2 error), normalized by max norm of all values visible to that query. Paired document-cluster bootstrap10,000 draws seed20261219; summarize all sample cases and by B. Secondary: candidate/High distance-count ratio, same versus matched-width, returned-key charges, exact-priority sampling error, native Flat geometry disagreements, pooled relative L2 and recall.

At epsilon0.1, report intrinsic sampling failures separately from oracle errors. A false-stable set is Low=Mid but its set differs from native Flat's B-item set. A harmful stable stop is stable, candidate error>0.1 and High error≤0.1. Also report stable cases disagreeing with float64 priority order. Agreement is never labeled verified exact retrieval. Preserve every regression and counterexample; no guarantees inferred from zero observed failures.

## Verification and failure policy

Independent checker uses raw activations and non-BLAS dot products; validates causal/local partitions, uniform seeds, lift priorities, Xbox ordering/drift, exact local+nonlocal attention, every saved output vector and all errors. Reconstruct selected sets, thresholds, stopping decisions, matched widths and additive work from raw native-call logs. Native distance counters are observations, not independently measured hardware events; validate provenance and composition rather than claiming an independent profiler. Small rational/Decimal controls verify ratio weighting and thresholds before scoring.

Preserve any environment, preparation or checker failure. Stop on nonfinite output, invalid native labels/counters or missing cases. A substantive amendment must precede any new scored run. Fresh execution compares all nontiming output fields; index nondeterminism must be reported rather than silently discarded. Do not change cohort, search widths, acceptance epsilon or primary outcome after observing results.

Pre-scoring numerical-check specification: retain native returned squared distances and compare them with non-BLAS float64 evaluation on the actual float32 Xbox geometry (absolute tolerance0.001); allow twice that tolerance only when checking native Flat boundary membership. Report mathematical-priority versus native-geometry membership disagreement separately. This tolerance does not change the attention-error epsilon or any routing choice. Recall fields for non-priority quality controls are undefined, rather than mislabeled priority-search recall.

## Prospective amendment: unit-radius geometry

The first frozen run completed but its independent distance check failed before endpoint analysis: the first native Flat distance differed by 0.005983982147881761 at radius squared 63034.49016829514. Results and the failed check are retained at `results/first`, sealed by `failures/attempt-01-checker.json`. No performance summary was examined.

For a new attempt, divide every Xbox key and its query by the same positive radius before float32 conversion. In exact arithmetic this multiplies squared distances by a positive constant and preserves their ordering; native float32 graph construction and retrieval may change, so this is a distinct run, not a repair of saved results. The independent checker separately reconstructs the scaled geometry. Preserve the 0.001 distance tolerance, 0.002 membership tolerance, cohort, seeds, widths, budgets, endpoints and all controls. Output goes only to `results/unit-radius`. This numerical-conditioning amendment does not assert that the stopping heuristic works.
