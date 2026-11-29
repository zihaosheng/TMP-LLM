# Large Language Model-Assisted Preparation of Transportation Management Plans: A Case Study with WisDOT WisTMP System

[Paper](https://arxiv.org/abs/2610.10650) | [Project & Demos](https://zihaosheng.github.io/TMP-LLM/) | [Fine-tuned Model](https://huggingface.co/zihaosheng/TMP-Qwen2.5-7B-Instruct-1M)

## Overview

LLM-TMP explores how large language models can help transportation practitioners
draft Transportation Management Plans (TMPs) for road construction work zones.
The study uses historical documents from the WisDOT WisTMP system to fine-tune
language models that draft one TMP section at a time.

This code release provides the **zero-shot and fixed 3-shot prompting baselines**.
Both use the original **Qwen2.5-7B-Instruct-1M**. The released
**TMP-Qwen2.5-7B-Instruct-1M** is the separately fine-tuned model from the study;
its merged weights and usage instructions are available on Hugging Face.

| Model | Role |
| --- | --- |
| [Qwen2.5-7B-Instruct-1M](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-1M) | Base model used by the zero-shot and 3-shot workflows below |
| [TMP-Qwen2.5-7B-Instruct-1M](https://huggingface.co/zihaosheng/TMP-Qwen2.5-7B-Instruct-1M) | Model fine-tuned on historical TMP documents |

## Task

Each request combines project information from **Sections 1–3** with an
instruction to generate one operational section:

| Section | Content |
| --- | --- |
| 4 | Work Zone Strategies |
| 5 | Work Zone Impacts |
| 6 | Traffic Analysis |
| 7 | Public Information Strategies |
| 8 | Incident Management Strategies |
| 9 | Staging Plans |

Sections are generated independently.

## Quick Start

The quick start uses Hugging Face Transformers and runs on **one NVIDIA GPU**.
The supplied settings target a 48 GB GPU. Install the dependencies from this
repository's directory:

```bash
pip install -r requirements-quickstart.txt
```

Project data and demonstration files are not included. Supply your own local
JSON files for the commands below.
The original base model is downloaded on first use if needed.

### Zero-shot

Generate the requested section using only your project's information and the
common system instruction:

```bash
python quickstart.py --method zero_shot --gpu 0 \
  --project /path/to/project.json
```

### 3-shot

Generate the same section after three fixed example input–answer pairs:

```bash
python quickstart.py --method three_shot --gpu 0 \
  --project /path/to/project.json \
  --examples /path/to/demonstrations.json
```

Both commands print the generated section. Change `--gpu` to select another GPU,
use `--model-path /path/to/Qwen2.5-7B-Instruct-1M` for a local copy of the base
model, or add `--show-prompt` to inspect the input without loading a model.

The project file is a JSON object with `instruction` and `input` fields.
For 3-shot, the demonstration file is a JSON list of exactly three records with
`instruction`, `input`, and `output` fields, all addressing the same target
section in a fixed order. Each input includes `TMP ID: <numeric ID>`, and each
instruction identifies a section from 4 to 9. Use distinct TMP IDs for the three
demonstrations and the current project. Keep these data files outside the repository.

## Data and Evaluation

The historical TMP dataset is not publicly released because of privacy
restrictions. The public Quick Start illustrates prompting and does not reproduce
the study's evaluation scores.

For batch evaluation with your own data, use a LLaMA-Factory environment
(validated with `0.9.6.dev0`) and the original Qwen model. Training and test files
are separate JSON lists with `instruction`, `input`, and `output` fields.
Inputs include `TMP ID: <numeric ID>`; instructions identify the target section.
The training set needs at least three distinct TMP IDs for each of Sections 4–9.

```bash
pip install -r requirements-metrics.txt
python prepare.py \
  --model-path /path/to/Qwen2.5-7B-Instruct-1M \
  --train /path/to/train.json \
  --test /path/to/test.json \
  --seed 42
python run.py --method both --gpu 0
python summarize.py
```

Batch experiments select three training examples per section with seed **42**,
then keep those examples and their order fixed across the test set. Both methods
use the same test data and run sequentially on the selected GPU. Test reference
answers are used only for scoring.

Predictions are saved under `artifacts/`. The report in `artifacts/summary.json`
contains overall and section-level BLEU-4, ROUGE-1, ROUGE-2, and ROUGE-L scores.
Evaluation follows the existing implementation: character-level BLEU-4 and ROUGE
F1 on a 0–100 scale. The full study results are available in the paper and model card.

## Intended Use

This project supports research and initial TMP drafting. Generated content needs
review by transportation practitioners before use in an actual project.

## Citation

```bibtex
@article{sheng2026large,
  title={Large Language Model-Assisted Preparation of Transportation Management Plans: A Case Study with {WisDOT} {WisTMP} System},
  author={Sheng, Zihao and Li, Pei and Huang, Zilin and Chen, Yen-Jung and Luo, Yuhao and Wan, Zhengyang and Parker, Steven T. and Noyce, David A. and Chen, Sikai},
  journal={arXiv preprint arXiv:2610.10650},
  year={2026},
  doi={10.48550/arXiv.2610.10650},
  url={https://arxiv.org/abs/2610.10650}
}
```

## Acknowledgments and License

The project builds on Qwen2.5 and LLaMA-Factory. See [LICENSE](LICENSE) for this
code release; model weights are distributed under the terms of their respective
model repositories. The evaluation function retains its LLaMA-Factory attribution.
