# Phase 12 experiment record

`dual_pair_replace_revision_projection` is the Phase 12 configuration reported as `Segmentor_14B_02` in DH2027 Table 1. Its four scoresheet checksums and unrounded metrics are recorded in [archived_scores.json](archived_scores.json). [by_work.tsv](by_work.tsv) gives the per-work counts, and [independent_recount.json](independent_recount.json) preserves the separate count of exact spans.

The training and selection scope is determined by the held-out work group. For fold 0, the Qwen reader scores come from fits on `12`, `13` and `23`. The mT5 evidence pools the readers for groups `1`, `2` and `3` together with the `123` fit. DisCuT uses `123` at epoch six. The same rule applies after omitting each of the other groups. Decoder selection uses the remaining works. The archived span prior was fitted upstream and its upper-stage labels were reused during inner calibration. [Experiment configuration](../config/experiment.json)

The archived Phase 12 evaluation counts 59 letters and 12 treatises, or 71 works in all. Page 1 of the proposal states 51 letters and 12 treatises. The 80.27%, 80.33% and 91.03% values reproduce the archive with 71 works. [Whole-work groups](../config/folds.json)

The `clean` evaluation removes marked reused material. It scores exact inclusive word spans in fully annotated sentences, averaging F1 first by work and then across works. The pooled score uses aggregate counts. Boundary F1 counts any confirmed internal cut, with unknown gaps masked. The `all` section of the metrics retains the historical counts before reuse exclusion.

CPU replay from the pinned component scores reproduced the archived cut arrays in all four folds and recovered all three reported F1 values. Refitting the final decoder on CPU recovered the same decoding choices, cuts and counts. The scores concern those held-out works. The CUDA test ran the full pipeline with fold 0 and divided two illustrative sentences into four cola. The original characters and word offsets were verified against the input. [Verification record](verification.json)
