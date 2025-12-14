import os
import random
import numpy as np
import pandas as pd
from datasets import Dataset
import evaluate
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn.functional as F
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

# ENSEMBLE: Multiple models for voting
ENSEMBLE_MODELS = [
    "microsoft/deberta-v3-base",
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "roberta-base",
]

# Hyperparameters
MAX_LENGTH = 128
PER_DEVICE_BATCH = 8
EVAL_BATCH = 16
SEED = 42
LEARNING_RATE = 1e-5
NUM_EPOCHS = 6
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
GRADIENT_ACCUMULATION_STEPS = 2

OUTPUT_DIR = "./results_ensemble"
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

# Text preprocessing
def clean_text(text, lowercase=False):
    import re
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'@URL\b', '', text)
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+', '@user', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[""\"]+', '"', text)
    text = re.sub(r"['']+", "'", text)
    text = re.sub(r'\s+', ' ', text).strip()
    if lowercase:
        text = text.lower()
    return text

# Apply cleaning (keep case for most models)
df['text'] = df['text'].apply(lambda x: clean_text(x, lowercase=False))

print("\n=== Class Distribution ===")
print(df['polarization'].value_counts())

# Split train/val
train_df, val_df = train_test_split(
    df, test_size=0.10, random_state=SEED, stratify=df["polarization"]
)
print(f"\nTrain size: {len(train_df)}, Val size: {len(val_df)}")

train_df = train_df.rename(columns={"polarization": "labels"})
val_df = val_df.rename(columns={"polarization": "labels"})

# Load dev set
dev_df = None
if os.path.exists(DEV_FILE):
    dev_df = pd.read_csv(DEV_FILE)
    dev_df['text'] = dev_df['text'].apply(lambda x: clean_text(x, lowercase=False))
    print(f"Dev set size: {len(dev_df)}")

# Class weights
label_counts = train_df["labels"].value_counts().to_dict()
total = sum(label_counts.values())
class_weights = [total / (2.0 * label_counts.get(i, 1)) for i in [0, 1]]
class_weights[1] *= 1.35  # Boost minority class
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)
print(f"\nClass weights: {class_weights}")

# Metrics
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

# Custom Trainer with class weights
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        # Forward pass with labels to let model compute loss internally first
        outputs = model(**inputs)
        logits = outputs.logits
        
        # Compute weighted loss
        loss_fct = CrossEntropyLoss(weight=class_weights_tensor.to(logits.device))
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        
        return (loss, outputs) if return_outputs else loss

# ===================== TRAIN EACH MODEL =====================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}")

trained_models = []
trained_tokenizers = []
val_predictions_all = []
dev_predictions_all = []

for model_idx, model_name in enumerate(ENSEMBLE_MODELS):
    print(f"\n{'='*60}")
    print(f"Training Model {model_idx + 1}/{len(ENSEMBLE_MODELS)}: {model_name}")
    print(f"{'='*60}")
    
    set_seed(SEED + model_idx)  # Slightly different seed for diversity
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    
    # Prepare datasets
    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True))
    val_ds = Dataset.from_pandas(val_df.reset_index(drop=True))
    
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )
    
    cols_to_remove = [c for c in train_ds.column_names if c not in ["labels"]]
    tokenized_train = train_ds.map(tokenize_fn, batched=True, remove_columns=cols_to_remove)
    tokenized_val = val_ds.map(tokenize_fn, batched=True, remove_columns=cols_to_remove)
    
    # Tokenize dev set
    tokenized_dev = None
    if dev_df is not None:
        dev_ds = Dataset.from_pandas(dev_df.reset_index(drop=True))
        dev_cols = ["id", "text", "polarization"]
        tokenized_dev = dev_ds.map(tokenize_fn, batched=True, 
                                    remove_columns=[c for c in dev_ds.column_names if c in dev_cols])
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        problem_type="single_label_classification",
        ignore_mismatched_sizes=True
    )
    
    # Disable gradient checkpointing to avoid backward pass issues
    # if hasattr(model, 'gradient_checkpointing_enable'):
    #     model.gradient_checkpointing_enable()
    
    # Adjust learning rate per model
    lr = LEARNING_RATE
    if "deberta" in model_name.lower():
        lr = 8e-6  # DeBERTa needs lower LR
    elif "twitter" in model_name.lower():
        lr = 1e-5
    
    model_output_dir = os.path.join(OUTPUT_DIR, f"model_{model_idx}")
    
    training_args = TrainingArguments(
        output_dir=model_output_dir,
        learning_rate=lr,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        per_device_eval_batch_size=EVAL_BATCH,
        num_train_epochs=NUM_EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=SEED + model_idx,
        save_total_limit=1,
        lr_scheduler_type="cosine",
    )
    
    trainer = WeightedTrainer(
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
    
    # Get validation predictions (probabilities)
    val_output = trainer.predict(tokenized_val)
    val_probs = F.softmax(torch.tensor(val_output.predictions), dim=1).numpy()
    val_predictions_all.append(val_probs)
    
    # Get dev predictions (probabilities)
    if tokenized_dev is not None:
        dev_output = trainer.predict(tokenized_dev)
        dev_probs = F.softmax(torch.tensor(dev_output.predictions), dim=1).numpy()
        dev_predictions_all.append(dev_probs)
    
    # Save model
    trainer.save_model(os.path.join(model_output_dir, "final"))
    tokenizer.save_pretrained(os.path.join(model_output_dir, "final"))
    
    # Individual model performance
    val_preds = val_probs.argmax(-1)
    val_f1 = f1_metric.compute(predictions=val_preds, references=val_df["labels"].values, average="macro")
    print(f"\n{model_name} Individual F1 Macro: {val_f1['f1']:.4f}")
    
    # Clear GPU memory
    del model, trainer
    torch.cuda.empty_cache()

# ===================== ENSEMBLE PREDICTIONS =====================
print(f"\n{'='*60}")
print("ENSEMBLE RESULTS")
print(f"{'='*60}")

# Average probabilities from all models
val_ensemble_probs = np.mean(val_predictions_all, axis=0)
val_ensemble_preds = val_ensemble_probs.argmax(-1)

# Ensemble validation metrics
y_true = val_df["labels"].values
print("\n=== Ensemble Validation Results ===")
ensemble_metrics = compute_metrics((val_ensemble_probs, y_true))
for k, v in ensemble_metrics.items():
    print(f"{k}: {v:.4f}")

print("\nClassification Report:")
print(classification_report(y_true, val_ensemble_preds, target_names=["Non-Polarized", "Polarized"]))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, val_ensemble_preds))

# ===================== ENSEMBLE DEV PREDICTIONS =====================
if dev_predictions_all:
    print(f"\n{'='*60}")
    print("Generating Ensemble Predictions for Dev Set")
    print(f"{'='*60}")
    
    # Average probabilities
    dev_ensemble_probs = np.mean(dev_predictions_all, axis=0)
    dev_ensemble_preds = dev_ensemble_probs.argmax(-1)
    
    # Also try weighted voting (give more weight to better models)
    # You can adjust weights based on individual model performance
    
    if "id" in dev_df.columns:
        ids = dev_df["id"].tolist()
    else:
        ids = list(range(len(dev_ensemble_preds)))
    
    out_df = pd.DataFrame({
        "id": ids,
        "polarization": dev_ensemble_preds,
    })
    
    out_df.to_csv(OUTPUT_PRED_CSV, index=False)
    print(f"Predictions saved to {OUTPUT_PRED_CSV}")
    print(f"\nPrediction Distribution:")
    print(out_df['polarization'].value_counts())
    
    # Also save with probabilities for analysis
    out_df_detailed = pd.DataFrame({
        "id": ids,
        "polarization": dev_ensemble_preds,
        "prob_0": dev_ensemble_probs[:, 0],
        "prob_1": dev_ensemble_probs[:, 1],
        "confidence": dev_ensemble_probs.max(axis=1),
    })
    out_df_detailed.to_csv("predictions_detailed.csv", index=False)
    print("Detailed predictions saved to predictions_detailed.csv")

print("\n" + "="*60)
print("ENSEMBLE TRAINING COMPLETE!")
print("="*60)
