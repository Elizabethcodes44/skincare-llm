# skincare-llm

[![DOI](https://zenodo.org/badge/github/1510207876.svg)](https://doi.org/10.5281/zenodo.25625389)

# Dry-Skin Moisturiser Ingredient Analyser

[![DOI](https://zenodo.org/badge/github/1510207876.svg)](https://doi.org/10.5281/zenodo.25625389)

A small language model that runs locally on one 12 GB GPU, reads a moisturiser's ingredient list, and explains each ingredient for people with dry skin: its official EU CosIng role, its chemical formula where one exists, possible irritants, and a rule-based verdict.

Final project for the Large Language Models course, Department of Computer Engineering, Sivas University of Science and Technology.
Author: Elizabeth Olubukonla Kujore. Lecturer: Prof. Dr. Metin Zontul.

## Results

Final evaluation on 124 held-out test products (split by brand, never seen in training):

| Condition | Role F1 | Verdict accuracy | Unsupported roles | Formula accuracy |
| --- | --- | --- | --- | --- |
| Zero-shot | 0.469 | 0.0% | 55.1% | 17.7% |
| Few-shot (2 examples) | 0.470 | 0.0% | 51.6% | 2.8% |
| Base model + RAG | 0.481 | 0.0% | 55.9% | 68.3% |
| **QLoRA + RAG (final model)** | **0.996** | **93.5%** | **0.0%** | **99.6%** |

Main findings:

- Fine-tuning taught the behaviour (answer format, six allowed roles, verdict rule); retrieval supplied the facts a 4B model cannot memorise.
- Examples in the prompt did not improve role labelling, and retrieval alone made the base model copy raw database labels as roles.
- Fine-tuning on RAG-style inputs gave the best scores and removed unsupported role claims on the test set.
- On six products from brands marketed to Black consumers, all baselines scored lower than on the full test set; the final model closed the gap (first indication only, n = 6).

Full results, including hallucination metrics and retrieval scores, are in `logs/`.

## How it works

1. **Data.** Real product ingredient lists from Open Beauty Facts (81,618 products filtered to 902 moisturisers), matched to official names in the EU CosIng database.
2. **Answer key.** Each ingredient's roles come from its CosIng functions; formulas come from PubChem via CAS numbers, only for single, defined substances.
3. **Split.** 674 training, 104 validation and 124 test products, split by brand with seed 42; no brand or identical product appears in two splits.
4. **Retrieval (RAG).** Hybrid search over 30,079 CosIng ingredients: BM25 plus bge-m3 embeddings (served by Ollama), merged with reciprocal rank fusion. The best match for each label ingredient is added to the prompt as a reference block.
5. **Fine-tuning.** Qwen3-4B-Instruct-2507 with QLoRA (4-bit NF4, LoRA rank 16, alpha 32, all attention and MLP layers, 0.81% of parameters trained) using Unsloth, on RAG-style prompts, completion-only loss, 2 epochs.
6. **Deployment.** The adapter is merged, converted to GGUF and quantized to Q5_K_M (7.7 GB to 2.75 GB), then served with Ollama.

## Repository contents

| Path | Contents |
| --- | --- |
| `skincare.ipynb` | Data preparation: downloading, cleaning, matching, PubChem formulas, brand split |
| `02_baseline.ipynb` | Zero-shot and few-shot baselines |
| `03_training.ipynb` | Fine-tuning runs 1 and 2 (without retrieval) |
| `04_rag.ipynb` | Retrieval index, retrieval evaluation, RAG data building |
| `05_training_rag.ipynb` | Final fine-tuning run 3 on RAG-style inputs |
| `06_logs.ipynb` | Training-log tables, results summary, weight information, hallucination metrics |
| `07_eval_run3.ipynb` | Final test evaluation, GGUF export and Ollama test |
| `data/` | Train, validation and test files (`*_rag.jsonl`), PubChem formulas, CosIng check list |
| `results/` | Raw model outputs for every condition |
| `logs/` | Results summaries, training logs, hallucination metrics, environment details |
| `Modelfile` | Ollama Modelfile with the matching chat template |
| `requirements.txt` | Exact Python package versions |

The trained weights are not stored in this repository because of their size.

## Reproducing the project

Environment used: Windows with WSL2 (Ubuntu), NVIDIA RTX 3060 12 GB, Miniconda, Python 3.11, Unsloth 2026.11.13, Transformers 5.17.0, PyTorch 2.14.1 (CUDA 13.0), Ollama 0.40.

```bash
conda create -n skincare-llm python=3.11 -y
conda activate skincare-llm
pip install -r requirements.txt
conda install -c conda-forge gcc gxx -y     # C compiler needed by Triton/Unsloth
ollama pull bge-m3                          # embedding model for retrieval
```

Run the notebooks in this order: `skincare.ipynb`, `02_baseline.ipynb`, `03_training.ipynb`, `04_rag.ipynb`, `05_training_rag.ipynb`, `07_eval_run3.ipynb`. Each notebook saves its outputs to `data/`, `outputs/`, `results/` or `logs/`, so later notebooks load files instead of repeating earlier steps.

To serve the final model with Ollama after exporting the GGUF file:

```bash
ollama create skincare-qwen -f Modelfile
```

The model must always receive the system instruction and the CosIng reference block, exactly as in training; without them it falls back to a free-text style.

## Limitations

- Not medical advice. The model describes ingredient chemistry and official EU functions; it does not diagnose skin conditions.
- The answer key follows CosIng's function labels, which describe a role in the formula, not a proven effect on skin.
- Open Beauty Facts is mostly European; products made for Black consumers are almost absent (six in the test set).
- Each condition was run once with one seed.

## Data and licences

- **Open Beauty Facts** data is available under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/). The data files in `data/` are derived from it and are shared under the same licence. Source: https://world.openbeautyfacts.org
- **CosIng** (European Commission cosmetic ingredient database): https://ec.europa.eu/growth/tools-databases/cosing/ (export used: https://huggingface.co/datasets/nad949/CosIng).
- **PubChem** (US National Library of Medicine): https://pubchem.ncbi.nlm.nih.gov/
- **Base model:** Qwen3-4B-Instruct-2507 by the Qwen team; see its model card for its licence.
- **Code** in this repository: MIT License.

## Citation

If you use this work, please cite the archived version:

> Kujore, E. O. (2026). Dry-Skin Moisturiser Ingredient Analyser: QLoRA fine-tuning with retrieval over the EU CosIng database (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25604368
