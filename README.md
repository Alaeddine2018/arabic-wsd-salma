# Arabic WSD on SALMA: encoders, heads and lexical information

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24632048.svg)](https://doi.org/10.5281/zenodo.24632048)

Code, data splits and predictions for the paper

> S. Bourzig, A. M. Alaeddine, A. Benabdallah. *Deep Learning Methods for Arabic Word Sense Disambiguation:
> Encoder Adaptation, Classification Heads and Lexical Baselines on SALMA*. Submitted to the International
> Journal of Intelligent Engineering and Systems.

We train sense classifiers on the [SALMA](https://sina.birzeit.edu/salma/) corpus and look at what actually
drives their accuracy: the representation (GloVe, ELMo, CAMeLBERT), whether CAMeLBERT is frozen or
fine-tuned, the classification head (linear, BiLSTM with attention, CNN, CNN + target vector), lexical
back-off through lemmas, and access to the candidate senses of each word.

## Main results

Mean over five sentence-grouped partitions (accuracy, %). Full tables are in `results/`.

| System | Candidates | Accuracy | Macro-F1 |
|---|---|---|---|
| MFS | no | 74.65 ± 1.02 | 57.89 |
| Back-off through CAMeL Tools lemmas | no | 86.88 ± 0.55 | 71.33 |
| BiLSTM, fine-tuned CAMeLBERT | no | 86.85 ± 0.66 | 63.81 |
| Linear head, fine-tuned CAMeLBERT | no | 88.25 ± 0.52 | 67.23 |
| MFS among the candidates | yes | 91.08 ± 0.42 | 75.58 |
| Context-gloss cross-encoder (TSV) | yes | 92.47 ± 1.00 | 78.44 |
| Linear head, fine-tuned CAMeLBERT | yes | 92.80 ± 0.22 | 77.52 |

In short: fine-tuning the encoder matters, the BiLSTM and CNN heads do not, a lemma back-off gets most of
the way, and the candidate list is worth about 4.5 points.

## Layout

```
wsd/                 library code
  data.py            reading SALMA, instances, sentence-grouped splits, sub-word windows
  baselines.py       MFS, MFS among candidates, lexical back-off
  features.py        GloVe, ELMo and frozen CAMeLBERT vectors
  models.py          Lin, BiLSTM, CNN and CNNT heads
  train.py           training loop (early stopping on validation accuracy)
  gloss.py           context-gloss cross-encoder (TSV)
  metrics.py         accuracy, macro scores, prediction files
scripts/
  prepare_salma.py   SALMA json -> data/salma.jsonl + data/glosses.json
  run.py             all neural models and MFS
  backoff.py         lexical back-off baselines
  arabglossbert.py   released ArabGlossBERT, no training
  analyze.py         every number of the paper, from the prediction files
  export_splits.py   writes splits/
splits/              sentence and instance ids of each partition, sense vocabularies
results/             predictions, learning curves and summary tables
```

## Setup

```bash
pip install -r requirements.txt
```

Download SALMA v1.1 from https://sina.birzeit.edu/salma/ (we do not redistribute it) and convert it:

```bash
mkdir -p data
python scripts/prepare_salma.py SALMA_SingleWord_Annotations.json data/salma.jsonl data/glosses.json
```

This should report 715 sentences. `run.py` then finds 20,163 instances, 2,450 gold senses and
5,744 word types. An instance is a token with at least two candidate concepts and exactly one with
score 100.

Extra resources, only for the models that need them:

- GloVe: the 256-d Arabic vectors from https://archive.org/download/arabic_corpus
- ELMo: NLPL model 136 (`pip install --no-deps elmoformanylangs`)
- Lemma back-off: `pip install camel-tools` and `camel_data -i disambig-mle-calima-msa-r13`

## Running

Every command runs the five seeds (42-46). A run is skipped when its prediction file already exists,
so you can restart an interrupted session.

```bash
D=data/salma.jsonl

# baselines (CPU)
python scripts/run.py --data $D --emb none
python scripts/run.py --data $D --emb none --candidates
python scripts/backoff.py $D

# CAMeLBERT, fine-tuned and frozen
python scripts/run.py --data $D --emb camelbert --heads Lin BiLSTM CNN CNNT --amp
python scripts/run.py --data $D --emb camelbert_frozen --heads Lin BiLSTM CNN CNNT

# fixed GloVe and ELMo vectors
python scripts/run.py --data $D --emb glove --glove arabic_glove_256.txt --heads BiLSTM CNN CNNT
python scripts/run.py --data $D --emb elmo --elmo elmo136/ --heads BiLSTM CNN CNNT

# CNN with a longer budget (note the '=' in --suffix)
python scripts/run.py --data $D --emb camelbert_frozen --heads CNN --epochs 60 --patience 10 --suffix=-e60

# candidate-constrained models and gloss-based systems
python scripts/run.py --data $D --emb camelbert --heads Lin BiLSTM --candidates --amp
python scripts/run.py --data $D --emb gloss --glosses data/glosses.json --amp
python scripts/arabglossbert.py --data $D --glosses data/glosses.json
```

`python scripts/run.py --data $D --emb camelbert --heads Lin --smoke` runs a tiny version to check the
installation. We ran everything on Kaggle with NVIDIA T4 GPUs. Fine-tuning CAMeLBERT takes about
5 minutes per epoch on one T4 with `--amp`.

Then, to rebuild the tables:

```bash
python scripts/analyze.py --data data/salma.jsonl --pred results/predictions --out results
```

## Protocol in a few lines

- **Splits.** Whole sentences go to test, validation and train until these hold 10/10/80% of the
  instances. The test part is used once per seed, after model selection on validation.
- **Flat protocol.** The output layer covers the 2,450 gold senses of the corpus (`splits/senses_flat.txt`),
  the same in every partition, and nothing is masked.
- **Candidate protocol.** The output covers 9,037 concepts (`splits/senses_candidates.txt`). Logits
  outside the target's candidate list are masked in training and at test time.
- **CAMeLBERT input.** The target with 40 words on each side, cut at 128 sub-words. A word is
  represented by its first sub-word. No instance hits the limit.
- **Window.** The target ± 4 words. Positions outside the sentence are zero vectors and are masked.
- **Training.** Cross-entropy without class weights, AdamW (weight decay 1e-4) and batch 32.
  Learning rates are 1e-3 for heads on fixed vectors, and 2e-5 for the encoder with 1e-3 for the head
  when fine-tuning. ReduceLROnPlateau monitors validation accuracy. Training runs for at most 30 epochs
  with patience 5. Nothing was tuned per model.
- **Metrics.** Macro P/R/F1 come from scikit-learn over the gold and predicted labels of the test part
  (`zero_division=0`). Paired differences use a bootstrap over test sentences, with 2,000 resamples
  in each partition.

## Results folder

- `predictions/pred_<model>_<flat|cand>_sent_seed<k>.csv`: one row per test instance (`sent_id`,
  token `index`, word, gold and predicted concept ids, number of candidates, whether the word was
  seen in training).
- `curves/`: validation accuracy and training loss per epoch.
- `scores.csv`, `scores_per_seed.csv`, `paired.csv`, `by_frequency.csv`, `by_lemma.csv`,
  `out_of_candidates.csv`, `by_pos.csv`, `near_duplicates.csv`: written by `analyze.py`.

Model names follow the pattern `<head>-<representation>`. The suffix `_frozen` means the encoder
was not trained, `-cand` means the candidate protocol and `-e60` means the 60-epoch CNN runs.
`MFS-cand` is MFS among the candidates and `TSV-camelbert-cand` is the cross-encoder.

## Citation

If you use this code, please cite the paper above and the SALMA paper:

```bibtex
@inproceedings{jarrar-etal-2023-salma,
  title     = {{SALMA}: {A}rabic Sense-Annotated Corpus and {WSD} Benchmarks},
  author    = {Jarrar, Mustafa and Malaysha, Sanad and Hammouda, Tymaa and Khalilia, Mohammed},
  booktitle = {Proceedings of ArabicNLP 2023},
  pages     = {359--369},
  year      = {2023},
  doi       = {10.18653/v1/2023.arabicnlp-1.29}
}
```

## License

Code: MIT. SALMA is distributed by its authors under its own terms.
