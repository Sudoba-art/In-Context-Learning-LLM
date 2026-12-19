# In-Context Learning with Phi-2 and Mistral-7B on SST-2 and RTE

An empirical study of how in-context learning (ICL) changes with the number of examples, the model size and the task type. Two language models are evaluated without any fine-tuning on two GLUE tasks.

## Setup

| | |
|---|---|
| Models | Phi-2 (Microsoft), Mistral-7B-Instruct v0.1 (8-bit) |
| Tasks | SST-2 (sentiment), RTE (textual entailment) |
| Settings | 0-, 1-, 2- and 4-shot |
| Data | 100 training examples for prompts, 100 validation examples for evaluation, seed 42 |
| Decoding | Deterministic (`do_sample=False`) |
| Metric | Accuracy; invalid outputs count as wrong |

## Results (accuracy)

**SST-2**

| Model | 0-shot | 1-shot | 2-shot | 4-shot |
|---|---|---|---|---|
| Phi-2 | 0.93 | 0.90 | 0.95 | 0.97 |
| Mistral-7B | 0.91 | 0.91 | 0.89 | 0.92 |

**RTE**

| Model | 0-shot | 1-shot | 2-shot | 4-shot |
|---|---|---|---|---|
| Phi-2 | 0.65 | 0.68 | 0.70 | 0.69 |
| Mistral-7B | 0.81 | 0.75 | 0.72 | 0.78 |

## Findings

- More examples do not always help. Accuracy often dips at intermediate shot counts, so ICL is sensitive to which examples are chosen.
- Model size matters most on the harder task: Mistral-7B clearly beats Phi-2 on RTE, while on SST-2 the smaller Phi-2 does as well or better.
- Task type matters: sentiment classification is easy and stable, entailment is harder and varies more.

## Files

- `sst2Full.ipynb` – SST-2 experiments, baseline comparison, delta-accuracy heatmaps and example predictions
- `rteFull.ipynb` – the same for RTE

Both notebooks were run on Google Colab with a GPU. The datasets and models are downloaded automatically from Hugging Face.

## Limitations

- Only 100 validation examples, so results vary by a few points
- RTE few-shot examples were not label-balanced
- Instruction formats differ between the two models
- Results are not directly comparable to fine-tuned baselines
