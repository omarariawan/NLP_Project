import os
import random
import numpy as np
import pandas as pd
from datasets import Dataset
import evaluate
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from torch.nn import CrossEntropyLoss

# ------------------------ CONFIG ------------------------
TRAIN_FILE = "train_eng.csv"
DEV_FILE = "dev_eng.csv"
OUTPUT_PRED_CSV = "predictions_polarization.csv"

# Best performing model for social media text
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# Optimized hyperparameters for best F1
MAX_LENGTH = 128
PER_DEVICE_BATCH = 16
EVAL_BATCH = 32
SEED = 42
LEARNING_RATE = 2e-5
NUM_EPOCHS = 10
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01

OUTPUT_DIR = "./results_best"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------- REPRODUCIBILITY ---------------------
def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed()

# ---------------------- LOAD DATA --------------------------
print("Loading data...")
df = pd.read_csv(TRAIN_FILE)
print(f"Loaded TRAIN shape: {df.shape}")

assert "text" in df.columns and "polarization" in df.columns

df = df.dropna(subset=["text", "polarization"]).reset_index(drop=True)
df["polarization"] = df["polarization"].astype(int)

# Text preprocessing - optimized for Twitter-RoBERTa
def clean_text(text):
    import re
    if pd.isna(text):
        return ""
    text = str(text)
    # Remove @URL placeholders
    text = re.sub(r'@URL\b', '', text)
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    # Twitter-RoBERTa expects @user for mentions
    text = re.sub(r'@\w+', '@user', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Lowercase - Twitter-RoBERTa was trained on lowercased text
    text = text.lower()
    return text

df['text'] = df['text'].apply(clean_text)

print("\n=== Class Distribution ===")
print(df['polarization'].value_counts())
print(f"\nClass 0: {(df['polarization']==0).sum()} ({(df['polarization']==0).mean()*100:.1f}%)")
print(f"Class 1: {(df['polarization']==1).sum()} ({(df['polarization']==1).mean()*100:.1f}%)")

# Use more data for training (only 8% for validation)
train_df, val_df = train_test_split(
    df, test_size=0.08, random_state=SEED, stratify=df["polarization"]
)
print(f"\nTrain size: {len(train_df)}, Val size: {len(val_df)}")

train_df = train_df.rename(columns={"polarization": "labels"})
val_df = val_df.rename(columns={"polarization": "labels"})

# Create datasets
train_ds = Dataset.from_pandas(train_df.reset_index(drop=True))
val_ds = Dataset.from_pandas(val_df.reset_index(drop=True))

# Load dev set
dev_df = None
test_ds = None
if os.path.exists(DEV_FILE):
    dev_df = pd.read_csv(DEV_FILE)
    dev_df['text'] = dev_df['text'].apply(clean_text)
    test_ds = Dataset.from_pandas(dev_df.reset_index(drop=True))
    print(f"Dev set size: {len(dev_df)}")

# -------------------- TOKENIZER -----------------------------
print(f"\nLoading tokenizer for {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

def tokenize_fn(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )

print("Tokenizing datasets...")
cols_to_remove = [c for c in train_ds.column_names if c not in ["labels"]]
tokenized_train = train_ds.map(tokenize_fn, batched=True, remove_columns=cols_to_remove)
tokenized_val = val_ds.map(tokenize_fn, batched=True, remove_columns=cols_to_remove)

tokenized_test = None
if test_ds is not None:
    test_cols = ["id", "text", "polarization"]
    tokenized_test = test_ds.map(tokenize_fn, batched=True, 
                                  remove_columns=[c for c in test_ds.column_names if c in test_cols])

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ---------------- CLASS WEIGHTS -----------
label_counts = train_df["labels"].value_counts().to_dict()
total = sum(label_counts.values())
# Compute balanced weights
weight_0 = total / (2.0 * label_counts[0])
weight_1 = total / (2.0 * label_counts[1])
# Boost minority class more aggressively
weight_1 *= 1.5
class_weights = torch.tensor([weight_0, weight_1], dtype=torch.float)
print(f"\nClass weights: [{weight_0:.4f}, {weight_1:.4f}]")

# ---------------- Metrics ------------------------
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")
precision_metric = evaluate.load("precision")
recall_metric = evaluate.load("recall")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(-1)
    
    accuracy = accuracy_metric.compute(predictions=predictions, references=labels)
    f1_macro = f1_metric.compute(predictions=predictions, references=labels, average="macro")
    f1_micro = f1_metric.compute(predictions=predictions, references=labels, average="micro")
    f1_binary = f1_metric.compute(predictions=predictions, references=labels, average="binary")
    precision = precision_metric.compute(predictions=predictions, references=labels, average="macro")
    recall = recall_metric.compute(predictions=predictions, references=labels, average="macro")
    
    return {
        "accuracy": accuracy["accuracy"],
        "f1_macro": f1_macro["f1"],
        "f1_micro": f1_micro["f1"],
        "f1_polarized": f1_binary["f1"],
        "precision_macro": precision["precision"],
        "recall_macro": recall["recall"],
    }

# ---------------- Custom Trainer ------------
class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        loss_fct = CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        
        return (loss, outputs) if return_outputs else loss

# ---------------- Training -----------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}")

if device == "cpu":
    PER_DEVICE_BATCH = 8

print(f"\n{'='*50}")
print("Starting Training")
print(f"{'='*50}")

# Load model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    problem_type="single_label_classification",
    ignore_mismatched_sizes=True
)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    per_device_eval_batch_size=EVAL_BATCH,
    num_train_epochs=NUM_EPOCHS,
    warmup_ratio=WARMUP_RATIO,
    weight_decay=WEIGHT_DECAY,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=50,
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    fp16=torch.cuda.is_available(),
    report_to="none",
    seed=SEED,
    save_total_limit=2,
    lr_scheduler_type="cosine",
)

trainer = WeightedTrainer(
    class_weights=class_weights,
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)

trainer.train()

# Evaluate
print(f"\n{'='*50}")
print("Final Evaluation on Validation Set")
print(f"{'='*50}")

eval_results = trainer.evaluate()
for key, value in eval_results.items():
    print(f"{key}: {value:.4f}")

val_predictions = trainer.predict(tokenized_val)
y_pred = val_predictions.predictions.argmax(-1)
y_true = val_df["labels"].values

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["Non-Polarized", "Polarized"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# Save model
trainer.save_model(os.path.join(OUTPUT_DIR, "final_model"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_model"))

# ------------------ Predict on dev set ------------------
if tokenized_test is not None:
    print(f"\n{'='*50}")
    print("Generating Predictions for Dev Set")
    print(f"{'='*50}")
    
    preds_output = trainer.predict(tokenized_test)
    y_pred = np.argmax(preds_output.predictions, axis=1)
    
    if "id" in dev_df.columns:
        ids = dev_df["id"].tolist()
    else:
        ids = list(range(len(y_pred)))
    
    out_df = pd.DataFrame({
        "id": ids,
        "polarization": y_pred,
    })
    
    out_df.to_csv(OUTPUT_PRED_CSV, index=False)
    print(f"Predictions saved to {OUTPUT_PRED_CSV}")
    print(f"\nPrediction Distribution:")
    print(out_df['polarization'].value_counts())

print("\n" + "="*50)
print("Training Complete!")
print("="*50)
