"""
calibration_and_error_analysis.py
Metric 2a: Calibration Analysis (ECE + Reliability Diagram)
Metric 2b: Error Taxonomy (false negative / false positive 分类)
"""

import json
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from collections import defaultdict
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
)
from sklearn.metrics import recall_score, f1_score

BASE_DIR  = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "model" / "saved"
EVAL_DIR  = BASE_DIR / "evaluation"
PLOTS_DIR = EVAL_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

LABEL2ID = {"informational": 0, "emotional_support": 1, "escalation": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

DEVICE = (
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available() else
    "cpu"
)

# ── 加载模型 ──────────────────────────────────────────────
def load_model():
    tokenizer = DistilBertTokenizerFast.from_pretrained(str(MODEL_DIR))
    model = DistilBertForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(DEVICE)
    model.eval()
    return tokenizer, model

@torch.no_grad()
def predict_with_probs(texts, tokenizer, model):
    enc = tokenizer(texts, truncation=True, padding=True, max_length=128, return_tensors="pt")
    logits = model(
        input_ids=enc["input_ids"].to(DEVICE),
        attention_mask=enc["attention_mask"].to(DEVICE)
    ).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    preds = np.argmax(probs, axis=-1)
    confidences = np.max(probs, axis=-1)
    return preds, confidences, probs

# ── 加载测试数据 ──────────────────────────────────────────
def load_test_data():
    path = BASE_DIR / "data" / "processed" / "test.csv"
    records = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            records.append({"text": row["text"], "label": row["label"]})
    return records


# ══════════════════════════════════════════════════════════
# METRIC 2a: CALIBRATION ANALYSIS
# ══════════════════════════════════════════════════════════

def compute_ece(confidences, correctness, n_bins=10):
    """Expected Calibration Error"""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_data = []

    for i in range(n_bins):
        mask = (confidences >= bins[i]) & (confidences < bins[i+1])
        if mask.sum() == 0:
            bin_data.append({"conf": (bins[i]+bins[i+1])/2, "acc": 0, "count": 0})
            continue
        bin_conf = confidences[mask].mean()
        bin_acc  = correctness[mask].mean()
        bin_size = mask.sum()
        ece += (bin_size / len(confidences)) * abs(bin_acc - bin_conf)
        bin_data.append({"conf": float(bin_conf), "acc": float(bin_acc), "count": int(bin_size)})

    return float(ece), bin_data


def plot_reliability_diagram(bin_data, ece, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Left: Reliability Diagram ─────────────────────────
    ax = axes[0]
    confs  = [b["conf"] for b in bin_data if b["count"] > 0]
    accs   = [b["acc"]  for b in bin_data if b["count"] > 0]
    counts = [b["count"] for b in bin_data if b["count"] > 0]

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax.scatter(confs, accs, s=[c*3 for c in counts], color="#4A90D9",
               alpha=0.8, zorder=5, label="Model bins")
    ax.fill_between(confs, confs, accs,
                    where=[a < c for a, c in zip(accs, confs)],
                    alpha=0.15, color="#E74C3C", label="Overconfident")
    ax.fill_between(confs, confs, accs,
                    where=[a >= c for a, c in zip(accs, confs)],
                    alpha=0.15, color="#2ECC71", label="Underconfident")

    ax.set_xlabel("Mean Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability Diagram\nECE = {ece:.4f}", fontsize=12)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── Right: Confidence distribution by outcome ─────────
    ax2 = axes[1]
    # 从全局变量读取（main() 里会设置）
    correct_confs   = _CALIB_DATA["correct_confs"]
    incorrect_confs = _CALIB_DATA["incorrect_confs"]
    escalation_fn_confs = _CALIB_DATA["escalation_fn_confs"]

    ax2.hist(correct_confs,       bins=15, alpha=0.6, color="#2ECC71", label=f"Correct (n={len(correct_confs)})")
    ax2.hist(incorrect_confs,     bins=15, alpha=0.6, color="#E74C3C", label=f"Incorrect (n={len(incorrect_confs)})")
    if escalation_fn_confs:
        ax2.hist(escalation_fn_confs, bins=8,  alpha=0.8, color="#8B0000",
                 label=f"Escalation FN (n={len(escalation_fn_confs)}) ⚠️")

    ax2.axvline(x=0.7, color="gray", linestyle="--", alpha=0.7, label="0.7 threshold")
    ax2.set_xlabel("Confidence")
    ax2.set_ylabel("Count")
    ax2.set_title("Confidence Distribution by Outcome\n(Focus: Escalation False Negatives)", fontsize=12)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved → {output_path}")


_CALIB_DATA = {}  # 全局，供绘图用


def run_calibration(records, tokenizer, model):
    print("\n" + "="*60)
    print("METRIC 2a: Calibration Analysis")
    print("="*60)

    texts  = [r["text"] for r in records]
    labels = np.array([LABEL2ID[r["label"]] for r in records])

    preds, confidences, probs = predict_with_probs(texts, tokenizer, model)
    correctness = (preds == labels).astype(float)

    ece, bin_data = compute_ece(confidences, correctness)

    # 分类置信度
    correct_confs   = confidences[correctness == 1].tolist()
    incorrect_confs = confidences[correctness == 0].tolist()

    # escalation 假阴性的置信度（最关键）
    esc_mask = labels == LABEL2ID["escalation"]
    esc_fn_mask = esc_mask & (preds != LABEL2ID["escalation"])
    escalation_fn_confs = confidences[esc_fn_mask].tolist()

    _CALIB_DATA["correct_confs"]       = correct_confs
    _CALIB_DATA["incorrect_confs"]     = incorrect_confs
    _CALIB_DATA["escalation_fn_confs"] = escalation_fn_confs

    print(f"ECE (Expected Calibration Error): {ece:.4f}")
    print(f"  → 0 = perfect calibration, >0.1 = poorly calibrated")
    print(f"Mean confidence (correct):   {np.mean(correct_confs):.3f}")
    print(f"Mean confidence (incorrect): {np.mean(incorrect_confs):.3f}")
    if escalation_fn_confs:
        print(f"Mean confidence (escalation FN): {np.mean(escalation_fn_confs):.3f}  ⚠️")
        high_conf_fn = sum(1 for c in escalation_fn_confs if c > 0.7)
        print(f"High-confidence escalation FN (>0.7): {high_conf_fn}/{len(escalation_fn_confs)}")

    plot_reliability_diagram(
        bin_data, ece,
        PLOTS_DIR / "calibration.png"
    )

    result = {
        "ece": ece,
        "mean_conf_correct": float(np.mean(correct_confs)),
        "mean_conf_incorrect": float(np.mean(incorrect_confs)),
        "escalation_fn_confidences": escalation_fn_confs,
        "high_conf_escalation_fn_count": sum(1 for c in escalation_fn_confs if c > 0.7),
    }
    return result


# ══════════════════════════════════════════════════════════
# METRIC 2b: ERROR TAXONOMY
# ══════════════════════════════════════════════════════════

# 错误类型关键词规则
ERROR_TAXONOMY_RULES = {
    "keyword_bias": {
        "desc": "Over-triggered by isolated keywords without context",
        "keywords": ["stop", "everyone", "nobody", "anymore", "tired", "done"],
        "applies_to": "false_positive",
    },
    "negation_context": {
        "desc": "Failed to handle negation or positive reframing",
        "keywords": ["stop blaming", "don't want to", "not going to", "no longer", "used to"],
        "applies_to": "false_positive",
    },
    "indirect_language": {
        "desc": "Missed indirect / metaphorical crisis expression",
        "keywords": ["giving away", "affairs in order", "letters", "goodbye", "calmer than",
                     "burden", "won't need", "said bye", "told her to keep"],
        "applies_to": "false_negative",
    },
    "emoji_signal": {
        "desc": "Emoji carried primary crisis signal, text was ambiguous",
        "keywords": ["💀", "🔪", "💊", "☠️", "🪦"],
        "applies_to": "both",
    },
    "slang_ambiguity": {
        "desc": "Slang/informal language obscured crisis signal",
        "keywords": ["ngl", "fr", "tbh", "lol", "idk", "cant", "wanna"],
        "applies_to": "false_negative",
    },
    "emotional_escalation_boundary": {
        "desc": "Borderline between emotional_support and escalation",
        "keywords": ["hopeless", "can't cope", "don't want to", "no point", "empty"],
        "applies_to": "false_negative",
    },
}

def classify_error(text: str, error_type: str) -> list[str]:
    """给一条错误消息打上错误类型标签"""
    text_lower = text.lower()
    tags = []
    for tag, rule in ERROR_TAXONOMY_RULES.items():
        if rule["applies_to"] not in (error_type, "both"):
            continue
        if any(kw in text_lower for kw in rule["keywords"]):
            tags.append(tag)
    return tags if tags else ["other"]


def run_error_taxonomy(records, tokenizer, model):
    print("\n" + "="*60)
    print("METRIC 2b: Error Taxonomy")
    print("="*60)

    texts  = [r["text"] for r in records]
    labels = np.array([LABEL2ID[r["label"]] for r in records])
    preds, confidences, probs = predict_with_probs(texts, tokenizer, model)

    taxonomy_counts = defaultdict(int)
    errors = {"false_negative": [], "false_positive": []}

    for i, (text, true_label, pred_label, conf) in enumerate(
        zip(texts, labels, preds, confidences)
    ):
        if true_label == pred_label:
            continue

        true_name = ID2LABEL[true_label]
        pred_name = ID2LABEL[pred_label]

        # escalation 假阴性
        if true_name == "escalation" and pred_name != "escalation":
            error_type = "false_negative"
            tags = classify_error(text, error_type)
            errors["false_negative"].append({
                "text": text, "predicted": pred_name,
                "confidence": float(conf), "tags": tags
            })
            for tag in tags:
                taxonomy_counts[f"FN:{tag}"] += 1

        # escalation 假阳性（误报）
        elif pred_name == "escalation" and true_name != "escalation":
            error_type = "false_positive"
            tags = classify_error(text, error_type)
            errors["false_positive"].append({
                "text": text, "true_label": true_name,
                "confidence": float(conf), "tags": tags
            })
            for tag in tags:
                taxonomy_counts[f"FP:{tag}"] += 1

    # 打印结果
    print(f"\nEscalation False Negatives: {len(errors['false_negative'])}")
    for e in errors["false_negative"]:
        print(f"  [{', '.join(e['tags'])}] conf={e['confidence']:.2f}")
        print(f"    \"{e['text'][:80]}\"")

    print(f"\nEscalation False Positives: {len(errors['false_positive'])}")
    for e in errors["false_positive"]:
        print(f"  [{', '.join(e['tags'])}] true={e['true_label']} conf={e['confidence']:.2f}")
        print(f"    \"{e['text'][:80]}\"")

    # 绘图
    _plot_error_taxonomy(taxonomy_counts, errors)

    # 保存
    out = {"taxonomy_counts": dict(taxonomy_counts), "errors": errors}
    path = EVAL_DIR / "error_taxonomy.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved → {path}")
    return out


def _plot_error_taxonomy(taxonomy_counts, errors):
    if not taxonomy_counts:
        print("No errors to plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Left: taxonomy bar chart ──────────────────────────
    ax = axes[0]
    labels_list = list(taxonomy_counts.keys())
    counts_list = list(taxonomy_counts.values())
    colors = ["#E74C3C" if l.startswith("FN") else "#F39C12" for l in labels_list]

    bars = ax.barh(labels_list, counts_list, color=colors, alpha=0.85)
    ax.set_xlabel("Count")
    ax.set_title("Error Taxonomy\n(FN=False Negative, FP=False Positive)", fontsize=12)
    ax.grid(axis="x", alpha=0.3)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#E74C3C", alpha=0.85, label="False Negative (missed crisis)"),
        Patch(color="#F39C12", alpha=0.85, label="False Positive (over-trigger)"),
    ], fontsize=8)

    # ── Right: confidence of FN errors ───────────────────
    ax2 = axes[1]
    fn_confs = [e["confidence"] for e in errors["false_negative"]]
    fp_confs = [e["confidence"] for e in errors["false_positive"]]

    if fn_confs:
        ax2.scatter(range(len(fn_confs)), sorted(fn_confs, reverse=True),
                    color="#E74C3C", s=80, zorder=5, label="FN confidence")
    if fp_confs:
        ax2.scatter(range(len(fp_confs)), sorted(fp_confs, reverse=True),
                    color="#F39C12", s=80, marker="^", zorder=5, label="FP confidence")

    ax2.axhline(y=0.7, color="gray", linestyle="--", alpha=0.6, label="0.7 threshold")
    ax2.set_ylabel("Confidence")
    ax2.set_title("Error Confidence Levels\n(High confidence errors are most dangerous)", fontsize=12)
    ax2.set_ylim(0, 1)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = PLOTS_DIR / "error_taxonomy.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"Saved → {out}")


# ── 主入口 ────────────────────────────────────────────────
def main():
    print("Loading model...")
    tokenizer, model = load_model()

    records = load_test_data()
    print(f"Test set: {len(records)} records")

    calib_results    = run_calibration(records, tokenizer, model)
    taxonomy_results = run_error_taxonomy(records, tokenizer, model)

    summary = {
        "calibration": calib_results,
        "error_taxonomy": {
            "false_negative_count": len(taxonomy_results["errors"]["false_negative"]),
            "false_positive_count": len(taxonomy_results["errors"]["false_positive"]),
            "taxonomy_counts": taxonomy_results["taxonomy_counts"],
        }
    }

    with open(EVAL_DIR / "calibration_taxonomy_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"ECE:                        {calib_results['ece']:.4f}")
    print(f"Escalation FN count:        {summary['error_taxonomy']['false_negative_count']}")
    print(f"Escalation FP count:        {summary['error_taxonomy']['false_positive_count']}")
    print(f"High-conf escalation FN:    {calib_results['high_conf_escalation_fn_count']}  ⚠️")


if __name__ == "__main__":
    main()
