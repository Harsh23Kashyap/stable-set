# Stable Set: agreement is not a retrieval certificate

A bounded extension of *Attention via Black-Box Vector Search* (Zharkov, Singal, Padaki and Andoni, arXiv2610.10135v2). This is a new small diagnostic, not a reproduction of the authors’ benchmark or a proof about approximate oracles.

## What was tested

Eight hash-selected Alice/Sherlock passages supply native Qwen2.5-0.5B attention projections. Two prefix lengths, two layers, two query heads, four query positions, four priority seeds and three returned-key budgets yield 3,072 cases. Local keys are evaluated exactly; the priority estimator approximates the remaining keys. Native FAISS HNSW searches use prospectively fixed widths. The candidate stops when Low and Mid return the same set; otherwise it uses High. All searches used to decide are charged.

## Finding

The candidate stopped early 77 times. In 64 of those cases its set differed from native exhaustive Flat search. No stable stop exceeded normalized error 0.1 while High stayed below that threshold in this cohort; that observation is not a safety guarantee.

Mean normalized error was 0.016773 for the candidate, 0.016786 for High, and 0.016753 for the single matched-width control. Candidate minus High was −0.0000127986, with paired eight-document bootstrap interval [−0.0000320694, −0.0000005963]. This small mean difference does not establish practical benefit: the candidate used 2.0022 times High’s total native distance evaluations and 1.7042 times matched-width’s. No wall-time speedup or downstream task improvement was measured.

Stable stops by returned-key budget: 29/1,024 at 16; 27/1,024 at 64; 21/1,024 at 128. Mean error differences do not have the same sign in every budget. The strongest matched-width control remains visible. Exact priority sampling itself has error; oracle and sampling effects must be separated. Native Flat and float64 mathematical-priority sets differ in 47 cases.

## Validation and retained failure

The initial unscaled Xbox run completed but failed its independent numerical distance check. It remains unchanged in results/first with failure provenance. A separately frozen amendment scaled both keys and queries to unit radius before a new run; cohort, seeds, search widths and tolerances were unchanged. The amended checker validates every one of 30,720 output vectors, all 12,288 native-call compositions and causal partitions; maximum output disagreement is 5.78e−15 and distance discrepancy 1.89e−7. Native counters are recorded observations, not independently profiled hardware events. Forty-two boundary ambiguities within the registered distance tolerance remain reported.

## Limits and useful application

The intended application is an inspection desk for proposed attention-search stopping rules: compare the returned sets, inspect the threshold item and exact local contribution, and export a source-bound counterexample. These are saved native outcomes, not live model inference. The paper already evaluates approximate FAISS search; the extension here is the explicitly charged stability stopping rule and its matched-width control. Eight documents, short contexts, one small model and one HNSW configuration cannot establish general behavior. A completed full rerun and hosted application verification are separate gates.
