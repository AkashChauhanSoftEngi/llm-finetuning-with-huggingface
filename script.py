from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, TrainingArguments, Trainer
from datasets import load_dataset
import os

# ---- Settings ----
model_name = "t5-small"
finetuned_path = "./my-finetuned-t5-small"

# True  = train/fine-tune
# False = don't train, just use existing fine-tuned model
TRAIN_MODEL = True

print("\n\n")
print("="*50)

# ---- 1. Load model + tokenizer ----
if (os.path.exists(finetuned_path) and TRAIN_MODEL!=True):
    print("Fine-tuned model already exists. Loading it...")

    tokenizer = AutoTokenizer.from_pretrained(finetuned_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(finetuned_path)

else:
    print("Fine-tuned model does not exist.")

    if TRAIN_MODEL:
        print("Training the model...")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        # ---- 2. Load your data ----
        dataset = load_dataset("json", data_files="my_data.jsonl")

        # ---- 3. Tokenize ----
        def tokenize(batch):

            print("🔥 TOKENIZE FUNCTION WAS CALLED")

            inputs = tokenizer(
                batch["input"],
                padding="max_length",
                truncation=True,
                max_length=64
            )

            targets = tokenizer(
                batch["target"],
                padding="max_length",
                truncation=True,
                max_length=16
            )
            
            inputs["labels"] = targets["input_ids"]

            print("LABELS:", inputs["labels"])
            print("TARGET IDS:", targets["input_ids"])

            return inputs

        tokenized = dataset.map(
            tokenize,
            batched=True,
            remove_columns=dataset["train"].column_names
        )

        # ---- 4. Training config ----
        args = TrainingArguments(
            output_dir="./t5-small-finetuned",
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_train_epochs=3,
            learning_rate=1e-3,
            optim="adafactor",
            save_strategy="epoch",
            logging_steps=1,
            report_to="none",
        )

        # ---- 5. Train ----
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tokenized["train"]
        )

        trainer.train()

        # ---- 6. Save the fine-tuned model ----
        model.save_pretrained(finetuned_path)
        tokenizer.save_pretrained(finetuned_path)

        print("Done. Model saved to:", finetuned_path)

    else:
        raise FileNotFoundError(
            "Fine-tuned model not found. Set TRAIN_MODEL = True to train it."
        )


# ---- 7. Quick sanity check ----
test_input = "summarize: The company reported quarterly revenue of $51 million, up 18% from last year, driven by strong growth in Cloud Services."

input_tokenized = tokenizer(test_input, return_tensors="pt")

output_tokenized = model.generate(
    **input_tokenized,
    max_new_tokens=30
)

output = tokenizer.decode(output_tokenized[0], skip_special_tokens=True)

# print("Test tokenized input:", input_tokenized)
print()
print("-"*50)
print("Test input:", test_input)
print("-"*50)
print("Test output:", output)
print("="*50)
print()
