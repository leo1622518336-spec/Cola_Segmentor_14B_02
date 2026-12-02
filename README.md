# Segmentor_14B_02

Segmentor_14B_02 identifies rhetorical cola in Latin prose. It returns cuts between the original words and preserves their spelling, punctuation and character offsets. This release reproduces the 14B two-stage configuration in Table 1 of Xulin Chen’s DH2027 short-paper proposal, *How Rhythm Tells the Truth? A Cola Segmentor for Cyprianic Latin Prose Based On Fine-Tuned Large Language Models*. Its Phase 12 experiment is `dual_pair_replace_revision_projection`.

For each held-out group, three Qwen3-14B adapters read a draft in forward and reverse word order. The decoder combines their gap scores with a Latin punctuation restorer, a masked mT5 segmentation editor and an epoch-six DisCuT segment-start reader. A span prior incorporates lexical, syntactic, prosodic and editorial evidence. The final decoder scores possible divisions and uses dynamic programming to select a segmentation that covers the sentence. The release contains the four fitted fold configurations.

## Archived evaluation

| Measure | Result |
| --- | ---: |
| Mean exact-span F1 across works | 80.27% |
| Pooled exact-span F1 | 80.33% |
| Sentence-internal boundary F1 | 91.03% |

The archived folds contain 71 works. The exact-span calculation covers 1,992 fully annotated sentences and 9,286 reference cola after reuse exclusion. The model proposed 9,313 spans and recovered 7,470 exactly. Boundary F1 uses known word gaps, including those in partly annotated sentences. [Results and protocol](results/EXPERIMENT.md)

## Verify and replay

Run these commands from the repository root with Python 3.10–3.12. `check` uses the standard library. `replay` uses NumPy, SciPy and the original corpus and cached component scores under `data/local/`.

```sh
python -m segmentor check
python -m pip install -r requirements.txt
python -m segmentor check --local
python -m segmentor replay
```

The replay applies the saved calibrators to the cached component scores, compares every cut with the archived fold sheets and recalculates the metrics. Add `--refit` to recalibrate and select the decoding rule inside each training partition. Both operations run on CPU and write to `runs/`.

## Segment a new text

Install a [CUDA build of PyTorch 2.8.0](https://pytorch.org/get-started/previous-versions/#v280), then install the remaining dependencies and prepare the pinned resources. The raw inference stack was assembled around `torch 2.8.0+cu128` and `transformers 4.57.3`. The frozen snapshots require about 39 GB of disk space. A 32 GiB BF16-capable GPU was used in the Phase 12 reader pilot. Allow additional memory for longer sentences.

```sh
python -m pip install -r requirements-neural.txt
python -m segmentor assets
python -m segmentor assets --verify-only
python -m segmentor predict examples/input.txt runs/example.json --fold 0
```

Turn the external GPU on before `predict` or `train` and check that `nvidia-smi` sees it. Downloads, checksum verification and replay can run with the GPU off. The prediction command checks that the required resources are present at their pinned sizes. `assets --from-workbench PATH` reuses verified local resources when a Phase 12 archive is available.

For a benchmark work, use its held-out fold from [the fold list](config/folds.json). For new prose, choose a fold explicitly and record it with the result. Supply UTF-8 text with ordinary sentence punctuation. Add `--roman-ordinals` for texts whose headings use `I.`, `II.`, and similar numbering. The JSON reports zero-based character offsets, sentence-relative word spans, one-based `cut_after` indices and the resulting text segments.

## Train a component

Stage the original training corpus as described in [Data and sources](data/README.md). The following commands illustrate the training scopes. The fitted neural readers write checkpoints and held-out scores to `runs/`.

```sh
python -m segmentor train qwen 12
python -m segmentor train mt5 123
python -m segmentor train discut 123
```

The 14B training run uses all six two-group pairs. The mT5 reader uses single groups, pairs and triples for the different levels of calibration. DisCuT uses pairs and triples with the sixth epoch fixed. `replay --refit` calibrates the final decoder on the archived parent and reader scores. [Experiment settings](config/experiment.json) · [Qwen training settings](config/qwen-training.json)

## Sources and release terms

The proposal and corpus attribution are recorded in [Data and sources](data/README.md). The project code and application checkpoints await a release license from the author. Upstream models and data have their own terms. The local training data and downloaded assets are ignored by Git.
