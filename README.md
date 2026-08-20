# Fine-Tuning a Transformer Model (T5) for Multi-Task NLP

A hands-on project fine-tuning Google's T5 (Text-to-Text Transfer Transformer) on a custom
multi-task dataset covering summarization, question answering, sentiment classification,
topic classification, and paraphrasing — all using a single unified model.

## What this project demonstrates

- **Transfer learning / fine-tuning**: adapting a pretrained transformer (`t5-small`, 60M
  parameters) to custom tasks using Hugging Face `transformers` and `datasets`.
- **Multi-task learning via text-to-text framing**: instead of training separate models per
  task, every task (summarize, answer, classify, paraphrase) is expressed as plain text in →
  plain text out, distinguished by a task-prefix (e.g. `summarize:`, `classify sentiment:`).
  This is the same technique used to train T5 and FLAN-T5 themselves.
- **Resource-constrained ML engineering**: the training pipeline was tuned to run on a
  consumer laptop (MacBook Air) rather than a GPU cluster — including memory-aware batch
  sizing, gradient accumulation, and the Adafactor optimizer to fit training within limited
  RAM. This mirrors real-world constraints when compute budgets are tight.
- **End-to-end ML workflow**: data preparation (JSONL), tokenization, training configuration,
  training loop execution, model checkpointing, and inference/evaluation.

## Tech stack

- Python 3.10
- Hugging Face `transformers` (model + tokenizer + `Trainer` API)
- Hugging Face `datasets` (data loading pipeline)
- Base model: [`t5-small`](https://huggingface.co/t5-small)

## Project structure

```
8-Fine-Tune-LLM/
├── script.py            # Training pipeline: load, tokenize, train, save, test
├── my_data.jsonl         # Custom multi-task training data (input/target pairs)
└── my-finetuned-t5-small/  # Output: fine-tuned model weights (generated after training)
```

## How it works, at a glance

1. Load a pretrained `t5-small` model and tokenizer.
2. Load and tokenize a custom dataset of (input, target) text pairs.
3. Fine-tune using Hugging Face's `Trainer`, with a training configuration optimized for
   low-memory environments (small batch size + gradient accumulation + Adafactor optimizer).
4. Save the fine-tuned model.
5. Run a quick inference test to confirm the model produces task-appropriate output.

## Sample result

Training loss decreased from **13.63 → 2.41** over 6 optimizer steps on a 17-example dataset,
confirming the training loop and gradient updates work correctly end-to-end.

```
Input:  "summarize: The company reported quarterly revenue of $51 million, up 18% from
         last year, driven by strong growth in Cloud Services."
Output: "The company reported quarterly revenue of $51 million, up 18% from last year."
```

This run used a deliberately small dataset (17 examples) to validate the full pipeline
before scaling up — a standard first step in any ML project, to catch data formatting and
infrastructure issues cheaply before investing in a larger training run.

## Next steps (in progress)

- Scale the dataset to 100+ examples per task for measurable quality improvement.
- Add a held-out evaluation set and quantitative metrics (ROUGE for summarization, accuracy
  for classification) instead of manual output inspection.
- Experiment with LoRA (parameter-efficient fine-tuning) to compare training efficiency
  against full fine-tuning on larger base models (e.g. `flan-t5-base`).

## Run it yourself

```bash
pip install transformers datasets torch
python3 script.py
```
