# Attention via Black-Box Vector Search

Stepan Zharkov, Krish Singal, Ashwin Padaki and Alexandr Andoni. arXiv2610.10135v2, under review. [Paper](https://arxiv.org/abs/2610.10135v2). All24 pages/1,629 extracted lines were read, including proofs, references, acknowledgments and experimental appendices. Page9 tables were inspected visually. Proofs were read, not independently verified.

The theoretical oracle returns exact top inner products. SoftmaxLift appends −log(u) to keys and1 to queries, retrieves K+1 priorities, and weights the selected K items by max(weight,threshold). Individual numerator/denominator sums have unbiased estimates; their normalized ratio is not automatically unbiased. Randomness is fixed in preprocessing, with guarantees for each fixed query.

The paper already compares approximate FAISS indexes and reports oracle recall and attention error. Its latency includes distinct instrumented and clean passes; the128K approximate CPU methods do not beat the original exact GPU baseline. The1M experiments use only eight examples and a hybrid CPU/GPU exact baseline. Robustness guarantees for approximate oracles remain open.

## Planned extension, not yet scored

Test a stopping heuristic that accepts an approximate priority sample when two increasing HNSW search widths return the same set. Compare it with one fixed larger search and a single search charged the same nominal sum of widths. Measure actual index distance computations, all returned-key charges and full attention-context error. Repeated agreement can miss the same unseen priorities; it must not be called a certificate.

Use actual native projections from a small public causal checkpoint, independently exact attention, a priority-sampling reference and simple top-k/uniform controls. Preserve exact recent-token attention rather than conflating local-window and nonlocal estimation errors. A native CPU study would be a bounded component diagnostic, not a reproduction of Llama/RULER128K–1M results. Full protocol, cohort and checker must be frozen before approximation outcomes. No official executable artifact was identified in the paper or scoped search; absence is not proven.
