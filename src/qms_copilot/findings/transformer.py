"""Fine-tune DistilBERT to grade audit findings (major / minor / OFI)."""

# %% Imports & config
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score, recall_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from qms_copilot.findings.baseline import SPLIT_SEED, TEXT_COL, load_split
from qms_copilot.data_gen.inspections import RAW_DIR

MODEL_NAME = "distilbert/distilbert-base-uncased"
LABELS = ["OFI", "major", "minor"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
MAX_LENGTH = 64  # longest training finding is 44 tokens
VAL_SIZE = 0.2
MODEL_DIR = RAW_DIR.parents[1] / "models" / "finding-grade"  # absolute, works from any folder


# %% Step 1: device
def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


# %% Step 2: data for the model
def split_validation(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(
        train, test_size=VAL_SIZE, stratify=train["grade"], random_state=SPLIT_SEED,
    )


def encode(df: pd.DataFrame, tokenizer) -> list[dict]:
    enc = tokenizer(df[TEXT_COL].tolist(), truncation=True, max_length=MAX_LENGTH)
    return [
        {"input_ids": ids, "attention_mask": mask, "labels": LABEL2ID[grade]}
        for ids, mask, grade in zip(enc["input_ids"], enc["attention_mask"], df["grade"])
    ]


# %% Step 3: train
def compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=1)
    major = LABEL2ID["major"]
    return {
        "macro_f1": f1_score(labels, pred, average="macro"),
        "major_recall": recall_score(labels, pred, labels=[major], average=None, zero_division=0)[0],
    }


def make_trainer(fit: pd.DataFrame, val: pd.DataFrame, tokenizer) -> Trainer:
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), label2id=LABEL2ID, id2label=dict(enumerate(LABELS)),
    )
    args = TrainingArguments(
        output_dir=MODEL_DIR,
        num_train_epochs=4,
        per_device_train_batch_size=16,
        learning_rate=5e-5,
        eval_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=SPLIT_SEED,
    )
    return Trainer(
        model=model,
        args=args,
        train_dataset=encode(fit, tokenizer),
        eval_dataset=encode(val, tokenizer),
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )


# %% Run
if __name__ == "__main__":
    print("device:", pick_device())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train, _ = load_split()
    fit, val = split_validation(train)
    print(f"fit={len(fit)} val={len(val)}")

    set_seed(SPLIT_SEED)
    trainer = make_trainer(fit, val, tokenizer)
    trainer.train()

    logits = trainer.predict(trainer.eval_dataset).predictions
    pred = [LABELS[i] for i in np.argmax(logits, axis=1)]
    print(classification_report(val["grade"], pred, digits=3, zero_division=0))

    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    print("saved to", MODEL_DIR)