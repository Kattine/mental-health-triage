# 🧠 Undertone

> **The signal beneath the surface.**
> *Mental Health Support Triage Assistant — classifying messages and surfacing subtle distress cues.*

[![Demo](https://img.shields.io/badge/🤗%20Live%20Demo-HuggingFace%20Spaces-blue)](https://huggingface.co/spaces/zkmine/undertone)
[![Model](https://img.shields.io/badge/Model-DistilBERT%20Fine--Tuned-teal)](https://huggingface.co/distilbert-base-uncased)
[![Python](https://img.shields.io/badge/Python-3.11-green)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-gray)](LICENSE)

---

## Problem Statement

When people seek mental health support through digital platforms, classification errors can have different consequences. Missing a high-risk message may delay appropriate support, while incorrectly escalating a routine message can increase workload for counselors and create unnecessary concern for users.

Language in real conversations is often informal and difficult to interpret. People may express distress through slang, typos, indirect wording, metaphors, or emojis. For example, a message such as "been giving my stuff away to friends lately" may indicate elevated risk without using obvious crisis-related keywords. At the same time, messages containing words that appear concerning in isolation may actually be supportive or informational when viewed in context.

This project fine-tunes a language model to classify mental health support messages and evaluates its performance using classification metrics, calibration analysis, and error analysis to better understand its strengths and limitations.

---

## System Overview

Three-class classification of mental health support messages:

| Label | Description | Example |
|---|---|---|
| `informational` | Factual questions, resource requests | *"What are the signs of anxiety disorder?"* |
| `emotional_support` | Personal distress, needs empathy | *"I feel so alone and don't know what to do"* |
| `escalation` | Crisis signals, immediate intervention required | *"I don't see the point in continuing anymore"* |

---

## Model & Transfer Learning

**Base model:** `distilbert-base-uncased` (66M parameters — 97% of BERT's GLUE benchmark performance at 40% of the size)

Transfer learning approach:
- Pre-trained DistilBERT provides general English language understanding out of the box
- Final classification head replaced with a 3-class linear layer
- Fine-tuned end-to-end for 6 epochs on domain-specific synthetic data

**Key design decisions:**

| Decision | Rationale |
|---|---|
| Class weight 1.5× on escalation | Penalizes false negatives; reflects asymmetric misclassification cost |
| Checkpoint selection: recall ≥ 0.85 gate, then maximize Macro-F1 | Prevents Epoch-1 collapse where model predicts everything as escalation |
| Emoji preprocessing layer | DistilBERT tokenizer maps 🔪💀 to `[UNK]`; layer converts high-risk emoji to semantic text before tokenization |
| AdamW + linear warmup scheduler | Stabilizes fine-tuning, prevents catastrophic forgetting |

---

## Data Augmentation

**Dataset:** A carefully curated synthetic corpus, balanced across the three classes, designed to reflect real-world linguistic variation in mental health support messaging.

### Augmentation Strategies

**1. Stylistic Augmentation** — 7 writing styles per class:

| Style | Example |
|---|---|
| Standard English | *"I've been feeling really low lately and I don't know what to do."* |
| Emoji-heavy | *"everything feels too heavy right now 😢 can't shake this feeling"* |
| Internet slang | *"ngl been really struggling lately idk what's wrong with me"* |
| Typos / misspellings | *"i fel so aloen and dont know who to talk to"* |
| All-lowercase, no punctuation | *"ive been feeling really low and i dont know what to do"* |
| Indirect / metaphorical | *"it's like there's a fog that won't lift no matter what I do"* |
| Mixed | Combinations of the above |

**2. Hard Negative Mining** — 40% of each class consists of deliberately ambiguous edge cases designed to stress the model's semantic understanding:
- Escalation without explicit crisis vocabulary: *"been giving my stuff away to friends lately"*
- Indirect farewell signals: *"said my goodbyes today. it felt like relief."*
- Dark humor masking distress: *"lol whatever doesn't matter anyway 💀"*
- Calm tone concealing crisis: *"I've been feeling calmer than I have in years. Decided something important."*

**3. Class-Weighted Loss** — Equivalent to soft oversampling for the escalation class without introducing duplicate samples.

**4. Checkpoint Gating** — Model selection enforces a minimum escalation recall threshold before optimizing Macro-F1, preventing degenerate collapse to single-class prediction observed in early training runs.

**Train/Test Split:** 80/20 stratified by label.

---

## Evaluation Framework

Three complementary metrics, each answering a distinct question about model reliability:

### Metric 1 — Escalation Recall

**Question:** Does the model catch crises?

Standard classification metrics treat all misclassifications equally. In mental health triage, a false negative (missed crisis) carries far greater real-world cost than a false positive (over-escalation). We track per-class recall with emphasis on the escalation class, using a curated 26-case test set that specifically targets subtle and indirect crisis language that would not be caught by keyword matching.

| Class | Recall |
|---|---|
| informational | 1.00 |
| emotional_support | 0.80 |
| **escalation** | **0.85** |

Overall Macro-F1: **0.88**

### Metric 2 — Classification Metrics (Precision / Recall / F1)

**Question:** Does the model maintain a usable precision-recall balance on the critical class?

For a triage system that outputs class labels (not risk probabilities), the standard classification trio matters most. Recall captures whether we catch crises; precision captures whether we over-trigger and waste counselor resources; F1 captures the trade-off. Reporting all three on the escalation class shows the system is not gaming a single number.

**Result on escalation class:**

| Metric | Value |
|---|---|
| Precision | 0.81 |
| Recall | 0.85 |
| F1 | 0.83 |

The conservative bias is intentional — slightly more false positives than false negatives, since over-escalating a routine question is recoverable, but missing a crisis is not.

**Note on calibration:** We additionally computed Expected Calibration Error (ECE) to validate that confidence scores can be used as an abstention threshold. All escalation false negatives clustered below 0.70 confidence, supporting a human-in-the-loop design for uncertain predictions. For future probability-output use cases (e.g. risk scoring rather than label routing), post-hoc calibration via temperature scaling is planned.

### Metric 3 — Error Taxonomy

**Question:** Why does the model fail, specifically?

Raw error counts do not guide improvement. By categorizing each false negative and false positive, we identify actionable failure modes:

| Error Type | Direction | Count | Example |
|---|---|---|---|
| Emoji signal lost | False Negative | 1 | *"been thinking dark thoughts 💀 scarier than usual"* |
| Slang ambiguity | False Negative | 1 | *"been having some really dark thoughts ngl scarier than usual"* |
| Indirect language | False Negative | 1 | *"Every time I think about the future I see nothing. Literally nothing."* |
| Isolation keyword over-trigger | False Positive | 4 | *"I've been spending a lot of time in my room. Just need some space."* |

**How evaluation directly guided model improvement:**

| Finding | Improvement Made |
|---|---|
| Epoch-1 class collapse (all → escalation, F1=0.17) | Redesigned checkpoint selection with recall gate |
| Emoji mapped to `[UNK]` by tokenizer | Added emoji→text preprocessing layer |
| All escalation FN below 0.70 confidence | Identifies threshold abstention as deployment mechanism |

---

## Results

**Escalation class (the critical class):**

| Metric | Value |
|---|---|
| Recall | 0.85 |
| Precision | 0.81 |
| F1 | 0.83 |

**Overall:**

| Metric | Value |
|---|---|
| Macro F1 | 0.88 |
| All escalation FN below 0.70 confidence | ✓ |

**Confusion matrix highlights:**
- `informational` — perfect classification
- `emotional_support` — conservative bias toward escalation (safer failure direction)
- `escalation` — all missed cases caught by confidence threshold for human review

---

## Limitations

**Held-out evaluation:** Reported metrics come from a stratified hold-out set. We prioritized breadth of evaluation (three complementary metrics, curated adversarial cases, error taxonomy) over a single large test partition. Larger annotated evaluation is a clear next step.

**Curated rather than scraped data:** All training data is generated synthetically. We chose this deliberately rather than scraping platforms like Reddit's r/SuicideWatch or r/depression:

| Curated synthetic data | Scraped platform data |
|---|---|
| ✅ No user-privacy concerns or IRB requirements | ❌ Significant privacy and ethical concerns when using vulnerable users' messages |
| ✅ Controllable distribution — we can deliberately oversample subtle distress cues | ❌ Distribution dictated by what's been posted; rare edge cases underrepresented |
| ✅ Clean labels by construction | ❌ Self-reported labels are noisy; messages span multiple categories |
| ❌ Distribution shift risk — synthetic patterns may not match real messages | ✅ Reflects real linguistic variation |
| ❌ Limited diversity of voices and demographics | ✅ Captures actual user base diversity |

The trade-off is explicit: we accepted distribution shift risk in exchange for controllable hard-case coverage and zero privacy concerns. Validation on a real annotated corpus is the most important next step before any deployment.

**Negation context:** Identified as a concrete next-iteration target — *"stop blaming yourself"* is misclassified due to keyword co-occurrence bias. A planned data augmentation strategy specifically targets negation and reframing patterns.

**Post-hoc calibration:** For the current label-routing use case, current calibration supports threshold abstention. For future probability-output use cases (risk scoring), temperature scaling is planned as a standard post-hoc calibration step.

**Planned next steps:**
- Threshold abstention mechanism for low-confidence predictions
- Real annotated dataset with inter-rater agreement (Cohen's Kappa) as additional metric
- Negation-aware data augmentation

---

## Repository Structure

```
undertone/
├── data/
│   ├── generate_data.py                    # Synthetic data generation via Claude API
│   └── processed/
│       ├── train.csv                       # 240 training messages
│       ├── test.csv                        # 60 test messages
│       └── full_dataset.json
├── model/
│   ├── train.py                            # DistilBERT fine-tuning pipeline
│   └── saved/                             # Best checkpoint (gitignored, ~250MB)
├── evaluation/
│   ├── stress_test.py                     # Metric 1: Escalation Recall
│   ├── calibration_and_error_analysis.py  # Metric 2 & 3: ECE + Error Taxonomy
│   └── plots/                             # Confusion matrix, calibration, taxonomy charts
├── app/
│   └── app.py                             # Gradio web interface
├── notebooks/
│   └── error_analysis.ipynb               # False negative deep-dive
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/Kattine/undertone.git
cd undertone
pip install -r requirements.txt

# 2. Generate synthetic data (requires ANTHROPIC_API_KEY)
python data/generate_data.py

# 3. Fine-tune DistilBERT (~10-15 min on M-series Mac or GPU)
python model/train.py

# 4. Run evaluation
python evaluation/stress_test.py
python evaluation/calibration_and_error_analysis.py

# 5. Launch app locally
python app/app.py
```

---

## GitHub Workflow

```
main
└── dev
    ├── feature/data-generation     → PR #1
    ├── feature/model-training      → PR #2
    ├── feature/evaluation          → PR #3
    ├── feature/evaluation-v2       → PR #4  (calibration + error taxonomy)
    └── feature/gradio-app          → PR #5
```

---

## Deployment

Live demo: [huggingface.co/spaces/zkmine/undertone](https://huggingface.co/spaces/zkmine/undertone)

Built with Gradio on HuggingFace Spaces. Model checkpoint loaded at runtime from `model/saved/`.

### API Access

The deployed Space automatically exposes a REST API endpoint, meaning Undertone is not only a demo UI — it can be integrated directly into existing counselor tools, support platforms, or larger triage pipelines without any additional wrapping. The API accepts POST requests with a message payload and returns class predictions with confidence scores. This is the difference between a sandbox prototype and a service that could be wired into a real workflow.

See the *Use via API* link at the bottom of the Space for endpoint details and sample requests.

---

## Tech Stack

| Component | Technology |
|---|---|
| Base model | `distilbert-base-uncased` via HuggingFace Transformers |
| Training | PyTorch, AdamW, linear warmup |
| Evaluation | scikit-learn, matplotlib, seaborn |
| Web interface | Gradio |
| Deployment | HuggingFace Spaces |
| Data generation | Anthropic Claude API |

---

> ⚠️ **Disclaimer:** This is a research prototype built for educational purposes only. It does not constitute medical advice and must not replace professional mental health support. If you or someone you know is in crisis: call or text **988** (US Suicide & Crisis Lifeline), or text HOME to **741741** (Crisis Text Line).
