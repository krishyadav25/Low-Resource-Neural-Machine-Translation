# Experiment 10 — Low-Resource English–Assamese Neural Machine Translation

**CNLP mini-project | Krish Yadav (500121939) and Dhruv (500124606)**

## Dataset
English–Assamese parallel sentence pairs used in the Kaggle training run. Dataset path previously used: `/kaggle/input/datasets/krishybrown/wmt2026-english-assamese/English-Assamese Training Data 2026.csv` (columns `en`, `as`). The original dataset contains 54,000 rows; the saved run reports 42,375 training pairs. Dataset provenance as an official WMT 2026 release has not been independently verified.

## Approach
- NLLB-200 distilled 600M pretrained multilingual sequence-to-sequence model
- English `eng_Latn` to Assamese `asm_Beng`
- LoRA parameter-efficient fine-tuning with two-GPU distributed training
- Train/validation/test processing, tokenization and translation generation
- Evaluation with SacreBLEU and chrF

## Recorded results (500 test samples)
| Model | SacreBLEU | chrF |
|---|---:|---:|
| Pretrained NLLB | 9.0814 | 37.2844 |
| Fine-tuned LoRA | **11.7589** | **39.1473** |

See `results/metrics.json`, `results/model_comparison.csv`, and `results/translation_examples.csv`.

## Run
1. Open `experiment_10.ipynb` on Kaggle with Internet and T4 x2 GPU.
2. Attach the English–Assamese CSV dataset.
3. Run setup, preprocessing and training-script creation cells in order.
4. The distributed training script is `train_ddp.py`; use the notebook's distributed launch instructions.
5. Run evaluation cells and save the final adapter and metrics.

## Artifacts
- `final_adapter/`: trained LoRA adapter and tokenizer files; the base NLLB model must be downloaded separately.
- `training_metrics.json`: saved training history.
- `results/`: metrics, comparison, translation examples.

The adapter is **not** a standalone full model. Load the base `facebook/nllb-200-distilled-600M` model and apply the adapter using PEFT.

Check dataset rights before redistribution. The raw training/validation/test CSVs and large duplicate checkpoints are intentionally omitted.
