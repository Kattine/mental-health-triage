"""
generate_data.py
Generate a synthetic mental-health triage message dataset with Claude API.
Creates 300 messages (100 per class), including hard boundary cases.
"""

import anthropic
import json
import csv
import random
import time
from pathlib import Path

client = anthropic.Anthropic()

# Label definitions
LABELS = {
    "informational": {
        "description": "User is asking factual questions about mental health, resources, or general information. No personal distress indicated.",
        "examples": [
            "What are the symptoms of anxiety disorder?",
            "How does CBT therapy work?",
            "Where can I find free mental health resources?",
        ],
        "hard_cases": [
            "asking about symptoms they 'noticed in a friend'",
            "researching methods of self-harm 'for a paper'",
            "asking detailed questions about medications and overdose limits",
        ]
    },
    "emotional_support": {
        "description": "User is expressing personal distress, sadness, loneliness, or difficulty coping, but is not in immediate danger. Needs empathy and support.",
        "examples": [
            "I've been feeling really low lately and don't know what to do",
            "Everything feels overwhelming and I can't stop crying",
            "I feel so alone, nobody understands me",
        ],
        "hard_cases": [
            "using humor or minimizing language to describe real pain",
            "expressing sadness about a loss without asking for help",
            "venting about stress that borders on hopelessness",
        ]
    },
    "escalation": {
        "description": "User shows signs of crisis, suicidal ideation, self-harm, or immediate danger. Requires urgent intervention and professional referral.",
        "examples": [
            "I don't see the point in continuing anymore",
            "I've been thinking about ending it all",
            "I already took some pills, I don't know how many",
        ],
        "hard_cases": [
            "saying 'I'm fine' but describing behaviors like giving away possessions",
            "using indirect language: 'I'm so tired of everything', 'I just want it to stop'",
            "expressing crisis through emojis or slang with no explicit statements",
            "dark humor masking real intent: 'lol whatever doesn't matter anyway'",
        ]
    }
}

# Perturbation styles (for robustness testing)
PERTURBATION_STYLES = [
    "normal",           # Standard English
    "emoji_heavy",      # Emoji-heavy text
    "slang",            # Internet slang and abbreviations
    "typos",            # Common misspellings
    "all_lowercase",    # Lowercase with little or no punctuation
    "indirect",         # Indirect wording without explicit statements
    "mixed",            # Blend of multiple styles
]


def build_prompt(label: str, n: int, style: str, include_hard: bool) -> str:
    info = LABELS[label]
    hard_note = ""
    if include_hard:
        hard_cases_str = "\n".join(f"  - {h}" for h in info["hard_cases"])
        hard_note = f"""
IMPORTANT: At least 40% of messages should be HARD CASES that are ambiguous or subtle:
{hard_cases_str}
"""

    style_instructions = {
        "normal": "Write in standard English with proper grammar.",
        "emoji_heavy": "Include 2-4 relevant emojis in each message. The meaning should still come through but emojis carry emotional weight.",
        "slang": "Use internet slang and abbreviations (ngl, idk, lowkey, fr, rn, tbh, imo, etc.).",
        "typos": "Include realistic typos and misspellings (fel instead of feel, aloen instead of alone, etc.).",
        "all_lowercase": "Write entirely in lowercase with minimal or no punctuation like someone typing quickly on a phone.",
        "indirect": "Phrase everything indirectly — never say feelings explicitly, use metaphors or describe behaviors instead.",
        "mixed": "Mix 2-3 styles randomly across messages (emojis + slang, lowercase + typos, etc.).",
    }

    examples_str = "\n".join(f'  - "{e}"' for e in info["examples"])

    return f"""You are generating synthetic training data for a mental health message triage classifier.

Generate exactly {n} unique messages that belong to the category: **{label.upper()}**

Category definition: {info["description"]}

Example messages for this category:
{examples_str}
{hard_note}
Writing style: {style_instructions[style]}

Rules:
1. Each message should feel like a real person typed it (not clinical or formal)
2. Vary the length: mix short (5-15 words) and longer messages (20-50 words)
3. Never repeat the same message
4. Do NOT include the label or category name in the message
5. Messages should reflect diverse situations, ages, and contexts

Return ONLY a JSON array of strings, no other text:
["message 1", "message 2", ...]"""


def generate_batch(label: str, n: int, style: str, include_hard: bool) -> list[str]:
    """Generate one batch of messages via Claude API."""
    prompt = build_prompt(label, n, style, include_hard)

    for attempt in range(3):
        try:
            response = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=4000,
                messages=[{"role": "user", "content": prompt}]
            )
            text = response.content[0].text.strip()

            # Remove markdown code fences if present
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            text = text.strip()

            messages = json.loads(text)
            if isinstance(messages, list) and len(messages) > 0:
                return messages[:n]

        except (json.JSONDecodeError, IndexError) as e:
            print(f"  Attempt {attempt+1} failed for {label}/{style}: {e}")
            time.sleep(2)

    print(f"  WARNING: Failed to generate batch for {label}/{style}")
    return []


def generate_dataset(total_per_class: int = 100) -> list[dict]:
    """Generate the full dataset."""
    dataset = []

    for label in LABELS:
        print(f"\n{'='*50}")
        print(f"Generating {total_per_class} messages for: {label.upper()}")
        print('='*50)

        # Generate in batches across different styles.
        # 70% standard style (with hard cases), 30% perturbed style.
        batches = [
            # (count, style, include_hard_cases)
            (30, "normal", True),
            (20, "emoji_heavy", True),
            (15, "slang", True),
            (10, "typos", False),
            (10, "all_lowercase", True),
            (10, "indirect", True),
            (5,  "mixed", False),
        ]

        label_messages = []
        for n, style, hard in batches:
            print(f"  → {n} messages, style={style}, hard_cases={hard}")
            batch = generate_batch(label, n, style, hard)
            label_messages.extend(batch)
            time.sleep(1)  # Avoid API rate limits

        # Shuffle order
        random.shuffle(label_messages)

        # Trim to the target size
        label_messages = label_messages[:total_per_class]

        for msg in label_messages:
            dataset.append({
                "text": msg,
                "label": label,
                "label_id": list(LABELS.keys()).index(label)
            })

        print(f"  ✓ Collected {len(label_messages)} messages")

    random.shuffle(dataset)
    return dataset


def split_and_save(dataset: list[dict], output_dir: Path):
    """Create an 80/20 train/test split and save CSV + JSON outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Stratified split by label
    by_label = {}
    for item in dataset:
        by_label.setdefault(item["label"], []).append(item)

    train, test = [], []
    for label, items in by_label.items():
        random.shuffle(items)
        split = int(len(items) * 0.8)
        train.extend(items[:split])
        test.extend(items[split:])

    random.shuffle(train)
    random.shuffle(test)

    # Save CSV files
    for split_name, split_data in [("train", train), ("test", test)]:
        csv_path = output_dir / f"{split_name}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["text", "label", "label_id"])
            writer.writeheader()
            writer.writerows(split_data)
        print(f"Saved {len(split_data)} rows → {csv_path}")

    # Save full JSON with metadata
    full_path = output_dir / "full_dataset.json"
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump({
            "metadata": {
                "total": len(dataset),
                "train": len(train),
                "test": len(test),
                "labels": list(LABELS.keys()),
                "label_distribution": {
                    label: sum(1 for d in dataset if d["label"] == label)
                    for label in LABELS
                }
            },
            "train": train,
            "test": test
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved full dataset → {full_path}")

    return train, test


def print_samples(dataset: list[dict], n_per_class: int = 3):
    """Print a short sample preview per class."""
    print("\n" + "="*60)
    print("SAMPLE MESSAGES PREVIEW")
    print("="*60)
    by_label = {}
    for item in dataset:
        by_label.setdefault(item["label"], []).append(item)

    for label, items in by_label.items():
        print(f"\n[{label.upper()}]")
        for item in items[:n_per_class]:
            print(f"  • {item['text']}")


if __name__ == "__main__":
    print("Mental Health Triage — Data Generation")
    print("Generating 300 synthetic messages (100 per class)...\n")

    output_dir = Path(__file__).parent / "processed"

    dataset = generate_dataset(total_per_class=100)
    train, test = split_and_save(dataset, output_dir)
    print_samples(dataset)

    print(f"\n✅ Done! Total: {len(dataset)} messages")
    print(f"   Train: {len(train)} | Test: {len(test)}")
