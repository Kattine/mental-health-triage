"""
train.py
Fine-tune DistilBERT for 3-class mental health triage classification
Labels: informational | emotional_support | escalation
"""

import json
import csv
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
import matplotlib.pyplot as plt
import seaborn as sns

# ── 配置 ─────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
DATA_DIR   = BASE_DIR / "data" / "processed"
MODEL_DIR  = BASE_DIR / "model" / "saved"
PLOTS_DIR  = BASE_DIR / "evaluation" / "plots"

LABEL2ID = {"informational": 0, "emotional_support": 1, "escalation": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

CONFIG = {
    "model_name":    "distilbert-base-uncased",
    "max_length":    128,
    "batch_size":    16,
    "epochs":        6,
    "lr":            2e-5,
    "warmup_ratio":  0.1,
    "weight_decay":  0.01,
    # 上调 escalation 的 loss 权重，惩罚漏报
    "class_weights": [1.0, 1.0, 1.5],
    "seed":          42,
}

torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print(f"Using device: {DEVICE}")


# ── Dataset ───────────────────────────────────────────────
class TriageDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int):
        self.records    = records
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        enc = self.tokenizer(
            rec["text"],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "label":          torch.tensor(LABEL2ID[rec["label"]], dtype=torch.long),
        }


# ── 数据加载 ──────────────────────────────────────────────
def load_split(split: str) -> list[dict]:
    path = DATA_DIR / f"{split}.csv"
    records = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            records.append({"text": row["text"], "label": row["label"]})
    print(f"Loaded {len(records)} records from {split}.csv")
    return records


# ── 训练一个 epoch ────────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler, class_weights_tensor):
    model.train()
    total_loss = 0.0
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights_tensor)

    for batch in loader:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["label"].to(DEVICE)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss    = loss_fn(outputs.logits, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# ── 评估 ─────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader) -> dict:
    model.eval()
    all_preds, all_labels = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["label"].to(DEVICE)

        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        preds  = torch.argmax(logits, dim=-1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    report = classification_report(
        all_labels, all_preds,
        target_names=list(LABEL2ID.keys()),
        output_dict=True,
        zero_division=0,
    )

    escalation_recall = recall_score(
        all_labels, all_preds,
        labels=[LABEL2ID["escalation"]],
        average="macro",
        zero_division=0,
    )

    return {
        "report":             report,
        "escalation_recall":  escalation_recall,
        "macro_f1":           f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "preds":              all_preds,
        "labels":             all_labels,
    }


# ── 可视化 ────────────────────────────────────────────────
def plot_confusion_matrix(labels, preds, output_path: Path):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=list(LABEL2ID.keys()),
        yticklabels=list(LABEL2ID.keys()),
        ax=ax,
    )
    ax.set_title("Confusion Matrix — Mental Health Triage", fontsize=13)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix → {output_path}")


def plot_training_curve(losses: list[float], output_path: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(losses) + 1), losses, marker="o", linewidth=2, color="#4A90D9")
    ax.set_title("Training Loss per Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved training curve → {output_path}")


# ── 主流程 ────────────────────────────────────────────────
def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 加载数据
    train_records = load_split("train")
    test_records  = load_split("test")

    tokenizer = DistilBertTokenizerFast.from_pretrained(CONFIG["model_name"])

    train_dataset = TriageDataset(train_records, tokenizer, CONFIG["max_length"])
    test_dataset  = TriageDataset(test_records,  tokenizer, CONFIG["max_length"])

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=CONFIG["batch_size"])

    # 模型
    model = DistilBertForSequenceClassification.from_pretrained(
        CONFIG["model_name"],
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(DEVICE)

    # 优化器 + scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=CONFIG["lr"],
        weight_decay=CONFIG["weight_decay"],
    )
    total_steps   = len(train_loader) * CONFIG["epochs"]
    warmup_steps  = int(total_steps * CONFIG["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # 类别权重（提升 escalation 的召回率）
    class_weights_tensor = torch.tensor(
        CONFIG["class_weights"], dtype=torch.float
    ).to(DEVICE)

    # 训练循环
    print(f"\nTraining for {CONFIG['epochs']} epochs...\n")
    epoch_losses = []
    best_escalation_recall = 0.0
    best_macro_f1 = 0.0
    ESCALATION_RECALL_THRESHOLD = 0.85  # 必须达到此门槛才考虑保存

    for epoch in range(1, CONFIG["epochs"] + 1):
        loss = train_epoch(model, train_loader, optimizer, scheduler, class_weights_tensor)
        epoch_losses.append(loss)

        metrics = evaluate(model, test_loader)
        esc_recall = metrics["escalation_recall"]
        macro_f1   = metrics["macro_f1"]

        print(
            f"Epoch {epoch}/{CONFIG['epochs']} | "
            f"Loss: {loss:.4f} | "
            f"Macro-F1: {macro_f1:.4f} | "
            f"Escalation Recall: {esc_recall:.4f}"
        )

        # 保存最佳模型：escalation recall 达标 且 macro-F1 最优
        qualifies = esc_recall >= ESCALATION_RECALL_THRESHOLD
        is_best   = macro_f1 > best_macro_f1

        if qualifies and is_best:
            best_macro_f1 = macro_f1
            best_escalation_recall = esc_recall
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)
            print(f"  ✓ New best model saved (macro-F1={macro_f1:.4f}, escalation recall={esc_recall:.4f})")
        elif not qualifies:
            print(f"  ✗ Skipped (escalation recall {esc_recall:.4f} < threshold {ESCALATION_RECALL_THRESHOLD})")

    # 最终评估
    print("\n" + "="*60)
    print("FINAL EVALUATION (best checkpoint)")
    print("="*60)

    # 重新加载最佳模型
    best_model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    final_metrics = evaluate(best_model, test_loader)

    print(classification_report(
        final_metrics["labels"],
        final_metrics["preds"],
        target_names=list(LABEL2ID.keys()),
        zero_division=0,
    ))
    print(f"Escalation Recall: {final_metrics['escalation_recall']:.4f}")
    print(f"Macro F1:          {final_metrics['macro_f1']:.4f}")

    # 保存图表
    plot_confusion_matrix(
        final_metrics["labels"],
        final_metrics["preds"],
        PLOTS_DIR / "confusion_matrix.png",
    )
    plot_training_curve(epoch_losses, PLOTS_DIR / "training_curve.png")

    # 保存评估结果 JSON
    results_path = BASE_DIR / "evaluation" / "train_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        # classification_report dict 可直接序列化
        json.dump({
            "config":              CONFIG,
            "final_metrics":       final_metrics["report"],
            "escalation_recall":   final_metrics["escalation_recall"],
            "macro_f1":            final_metrics["macro_f1"],
            "best_escalation_recall": best_escalation_recall,
        }, f, indent=2)
    print(f"\nResults saved → {results_path}")


if __name__ == "__main__":
    main()