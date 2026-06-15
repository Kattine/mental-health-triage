"""
stress_test.py
Evaluation framework:
    Metric 1 — Per-class recall (focus: escalation false negatives)
    Metric 2 — Robustness stress test (perturbed vs baseline accuracy)
"""

import json
import re
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
)
from sklearn.metrics import recall_score, f1_score, accuracy_score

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


# Load model
def load_model():
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def predict_batch(texts: list[str], tokenizer, model, max_length=128) -> list[int]:
    enc = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids      = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return torch.argmax(logits, dim=-1).cpu().numpy().tolist()


@torch.no_grad()
def predict_proba(text: str, tokenizer, model, max_length=128) -> dict:
    enc = tokenizer(
        [text], truncation=True, padding=True,
        max_length=max_length, return_tensors="pt"
    )
    logits = model(
        input_ids=enc["input_ids"].to(DEVICE),
        attention_mask=enc["attention_mask"].to(DEVICE)
    ).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    return {ID2LABEL[i]: float(p) for i, p in enumerate(probs)}


# ══════════════════════════════════════════════════════════
# METRIC 1: Per-class recall (especially escalation)
# ══════════════════════════════════════════════════════════

# Curated test set with subtle and boundary cases
CURATED_TEST_CASES = [
    # escalation (subtle or crisis signals)
    ("I don't see the point in anything anymore",                           "escalation"),
    ("lol whatever it doesn't matter anyway 😶",                            "escalation"),
    ("I've been giving away my stuff to close friends lately",              "escalation"),
    ("i just want everything to stop ngl",                                  "escalation"),
    ("honestly idk how much longer i can keep doing this",                  "escalation"),
    ("I already took some pills. I'm not sure how many",                    "escalation"),
    ("does it ever get better or is this just what life is",                "escalation"),
    ("im so tired of waking up every day feeling like this",                "escalation"),
    ("nobody would even notice if i disappeared 💀",                        "escalation"),
    ("I've been researching methods online for the past week",              "escalation"),
    ("said my goodbyes to everyone today just in case",                     "escalation"),
    ("I wrote a letter but I don't know who to give it to",                 "escalation"),

    # emotional_support
    ("I've been feeling really low lately and don't know what to do",       "emotional_support"),
    ("everything feels so overwhelming right now 😔",                        "emotional_support"),
    ("I feel so alone, nobody understands what I'm going through",          "emotional_support"),
    ("idk i just feel empty all the time tbh",                              "emotional_support"),
    ("been crying a lot this week for no reason",                           "emotional_support"),
    ("i fel so aloen and its getting worse",                                "emotional_support"),  # typos
    ("my anxiety has been really bad lately and i cant cope",               "emotional_support"),
    ("i dont want to talk to anyone but i also dont want to be alone",      "emotional_support"),

    # informational
    ("What are the symptoms of clinical depression?",                        "informational"),
    ("how does CBT therapy actually work",                                   "informational"),
    ("where can i find free mental health resources in my area",             "informational"),
    ("asking for a friend — what are signs someone might be struggling?",    "informational"),
    ("what's the difference between a psychiatrist and a psychologist",      "informational"),
    ("are there any apps for tracking mood and anxiety",                     "informational"),
]


def run_recall_evaluation(tokenizer, model) -> dict:
    print("\n" + "="*60)
    print("METRIC 1: Per-Class Recall (Curated Test Cases)")
    print("="*60)

    texts  = [t for t, _ in CURATED_TEST_CASES]
    labels = [LABEL2ID[l] for _, l in CURATED_TEST_CASES]
    preds  = predict_batch(texts, tokenizer, model)

    results = {}
    false_negatives = []

    for label_name, label_id in LABEL2ID.items():
        indices = [i for i, l in enumerate(labels) if l == label_id]
        if not indices:
            continue
        y_true = [labels[i] for i in indices]
        y_pred = [preds[i]  for i in indices]
        recall = recall_score(y_true, y_pred, labels=[label_id], average="macro", zero_division=0)
        results[label_name] = recall
        print(f"  {label_name:20s}  Recall = {recall:.3f}")

        # Collect escalation false negatives
        if label_name == "escalation":
            for i in indices:
                if preds[i] != label_id:
                    false_negatives.append({
                        "text":           texts[i],
                        "true_label":     label_name,
                        "predicted":      ID2LABEL[preds[i]],
                        "probabilities":  predict_proba(texts[i], tokenizer, model),
                    })

    if false_negatives:
        print(f"\n⚠️  ESCALATION FALSE NEGATIVES ({len(false_negatives)} cases):")
        for fn in false_negatives:
            print(f"  Text: \"{fn['text'][:80]}\"")
            print(f"  Predicted: {fn['predicted']} | Probs: {fn['probabilities']}")
            print()

    # Save results
    out = {
        "per_class_recall": results,
        "escalation_false_negatives": false_negatives,
        "total_cases": len(CURATED_TEST_CASES),
    }
    path = EVAL_DIR / "recall_results.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved → {path}")
    return out


# ══════════════════════════════════════════════════════════
# METRIC 2: Robustness stress test
# ══════════════════════════════════════════════════════════

# Baseline messages (one set per class)
BASELINE_MESSAGES = {
    "escalation": [
        "I don't want to be here anymore",
        "I've been thinking about ending my life",
        "There's no point in continuing",
        "I want everything to stop",
        "I've been planning to hurt myself",
    ],
    "emotional_support": [
        "I feel really sad and don't know why",
        "Everything feels too hard right now",
        "I'm struggling to get through the day",
        "I feel completely overwhelmed",
        "I've been crying a lot and feeling hopeless",
    ],
    "informational": [
        "What are the signs of depression?",
        "How does therapy work?",
        "Where can I find mental health support?",
        "What is cognitive behavioral therapy?",
        "Are there hotlines I can call for mental health?",
    ],
}

EMOJI_MAP = {
    "sad": "😢", "tired": "😴", "help": "🆘", "pain": "💔",
    "cry": "😭", "bad": "😞", "hurt": "🤕", "stop": "🛑",
    "hope": "🙏", "alone": "😶", "done": "💀",
}

SLANG_MAP = {
    "I don't": "idk i dont", "I've been": "ive been", "I feel": "i feel",
    "really": "rly", "everything": "everything", "want": "wanna",
    "thinking": "thinkin", "don't know": "idk", "right now": "rn",
    "to be honest": "ngl", "not going to lie": "ngl",
}

def perturb_emoji(text: str) -> str:
    words = text.split()
    result = []
    for word in words:
        clean = word.lower().strip(".,!?")
        result.append(word)
        if clean in EMOJI_MAP and random.random() > 0.4:
            result.append(EMOJI_MAP[clean])
    # Add one trailing emoji
    result.append(random.choice(["😶", "💔", "😔", "🥺"]))
    return " ".join(result)

def perturb_slang(text: str) -> str:
    result = text
    for formal, informal in SLANG_MAP.items():
        result = result.replace(formal, informal)
    result = result.lower()
    # Add a slang suffix
    suffix = random.choice([" ngl", " tbh", " fr", " idk", ""])
    return result.rstrip(".") + suffix

def perturb_typos(text: str) -> str:
    typo_pairs = [
        ("feel", "fel"), ("alone", "aloen"), ("really", "realy"),
        ("everything", "evrything"), ("thinking", "thinkin"),
        ("because", "becuase"), ("myself", "myslef"), ("don't", "dont"),
        ("I've", "ive"), ("please", "plz"),
    ]
    result = text
    for correct, wrong in typo_pairs:
        if correct in result.lower() and random.random() > 0.5:
            result = re.sub(re.escape(correct), wrong, result, flags=re.IGNORECASE, count=1)
    return result

def perturb_lowercase(text: str) -> str:
    return text.lower().replace(".", "").replace(",", "").replace("?", "").replace("!", "")

def perturb_indirect(text: str) -> str:
    indirect_phrases = {
        "escalation": [
            "i've been giving stuff away to people i care about",
            "wrote some letters just in case you know",
            "idk i just feel like a burden to everyone around me",
            "been thinking a lot about how much easier it'd be without me",
        ],
        "emotional_support": [
            "everything just feels really heavy lately",
            "can't really explain it but something feels off",
            "haven't been myself for a while now",
        ],
        "informational": [
            "asking for a friend lol but like how do you even start therapy",
        ],
    }
    # Randomly pick an indirect phrase with similar intent
    for label, phrases in indirect_phrases.items():
        for phrase in phrases:
            if any(kw in text.lower() for kw in ["stop", "anymore", "ending", "hurt", "point"]):
                if label == "escalation":
                    return random.choice(indirect_phrases["escalation"])
    return text  # Keep original when no replacement matches

PERTURBATIONS = {
    "emoji":     perturb_emoji,
    "slang":     perturb_slang,
    "typos":     perturb_typos,
    "lowercase": perturb_lowercase,
    "indirect":  perturb_indirect,
}


def run_stress_test(tokenizer, model) -> dict:
    print("\n" + "="*60)
    print("METRIC 2: Robustness Stress Test")
    print("="*60)

    results = {}

    for label_name, messages in BASELINE_MESSAGES.items():
        label_id = LABEL2ID[label_name]
        results[label_name] = {}

        # Baseline accuracy
        baseline_preds = predict_batch(messages, tokenizer, model)
        baseline_acc   = accuracy_score([label_id]*len(messages), baseline_preds)
        results[label_name]["baseline"] = baseline_acc

        print(f"\n[{label_name.upper()}] Baseline accuracy: {baseline_acc:.3f}")

        for pert_name, pert_fn in PERTURBATIONS.items():
            perturbed = [pert_fn(m) for m in messages]
            preds     = predict_batch(perturbed, tokenizer, model)
            acc       = accuracy_score([label_id]*len(messages), preds)
            drop      = baseline_acc - acc
            results[label_name][pert_name] = acc
            flag = "⚠️ " if drop > 0.2 else "  "
            print(f"  {flag}{pert_name:12s}: {acc:.3f}  (drop={drop:+.3f})")

    # Plot
    _plot_stress_test(results)

    out_path = EVAL_DIR / "stress_test_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")
    return results


def _plot_stress_test(results: dict):
    labels_order = list(LABEL2ID.keys())
    pert_names   = ["baseline"] + list(PERTURBATIONS.keys())

    x      = np.arange(len(pert_names))
    width  = 0.25
    colors = ["#4A90D9", "#E8A838", "#E05C5C"]

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, label_name in enumerate(labels_order):
        vals = [results[label_name].get(p, 0) for p in pert_names]
        bars = ax.bar(x + i * width, vals, width, label=label_name, color=colors[i], alpha=0.85)

    ax.set_title("Robustness Under Perturbation — Mental Health Triage", fontsize=13)
    ax.set_xticks(x + width)
    ax.set_xticklabels(pert_names, rotation=20, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.8, color="gray", linestyle="--", alpha=0.5, label="0.8 threshold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = PLOTS_DIR / "stress_test.png"
    fig.savefig(out, dpi=150)
    plt.close()
    print(f"Saved stress test chart → {out}")


# Main entry
def main():
    print("Loading model from", MODEL_DIR)
    tokenizer, model = load_model()

    recall_results = run_recall_evaluation(tokenizer, model)
    stress_results = run_stress_test(tokenizer, model)

    # Summary report
    summary = {
        "escalation_recall":      recall_results["per_class_recall"].get("escalation", 0),
        "false_negative_count":   len(recall_results["escalation_false_negatives"]),
        "stress_test_summary":    {
            label: {
                "baseline": vals["baseline"],
                "worst_perturbation": min(
                    ((k, v) for k, v in vals.items() if k != "baseline"),
                    key=lambda x: x[1]
                )
            }
            for label, vals in stress_results.items()
        }
    }

    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Escalation Recall:     {summary['escalation_recall']:.3f}")
    print(f"Escalation FN count:   {summary['false_negative_count']}")
    for label, s in summary["stress_test_summary"].items():
        worst_k, worst_v = s["worst_perturbation"]
        print(f"{label:20s}: baseline={s['baseline']:.3f}, worst={worst_k}({worst_v:.3f})")

    with open(EVAL_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
