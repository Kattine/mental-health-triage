# 🧠 Undertone

> **The signal beneath the surface.**
> *Mental Health Support Triage Assistant — classifying support messages into informational, emotional support, and escalation categories.*

[![Demo](https://img.shields.io/badge/🤗%20Live%20Demo-HuggingFace%20Spaces-blue)](https://huggingface.co/spaces/zkmine/undertone)
[![Model](https://img.shields.io/badge/Model-DistilBERT%20Fine--Tuned-teal)](https://huggingface.co/distilbert-base-uncased)
[![Python](https://img.shields.io/badge/Python-3.11-green)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-gray)](LICENSE)

---

## Problem Statement

When people seek mental health support through digital platforms, classification errors can have different consequences. Missing a high-risk message may delay appropriate support, while incorrectly escalating a routine message can increase workload for counselors and create unnecessary concern for users.

Language in real conversations is often informal and difficult to interpret. People may express distress through slang, typos, indirect wording, metaphors, or emojis. For example, a message such as *"been giving my stuff away to friends lately"* may indicate elevated risk without using obvious crisis-related keywords. At the same time, messages containing words that appear concerning in isolation may actually be supportive or informational when viewed in context.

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

**Base model:** `distilbert-base-uncased` (66M parameters), a lightweight transformer model derived from BERT.

Transfer learning approach:
- Pre-trained DistilBERT provides general English language understanding out of the box
- Final classification head replaced with a 3-class linear layer
- Fine-tuned end-to-end for 6 epochs on the project's domain-specific dataset

**Key design decisions:**

| Decision | Rationale |
|---|---|
| Class weight 1.5× on escalation | Penalizes false negatives; reflects asymmetric misclassification cost |
| Checkpoint selection: recall ≥ 0.85 gate, then maximize Macro-F1 | Prevents Epoch-1 collapse where model predicts everything as escalation |
| Emoji preprocessing layer | DistilBERT tokenizer maps 🔪💀 to `[UNK]`; layer converts high-risk emoji to semantic text before tokenization |
| AdamW + linear warmup scheduler | Stabilizes fine-tuning, prevents catastrophic forgetting |

---

## Data Augmentation

**Dataset:** A synthetic dataset designed to cover multiple communication styles and edge cases, balanced across the three classes.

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
- Behavioral signals without keywords: *"I've been getting my affairs in order lately"*
- Dark humor masking distress: *"lol whatever doesn't matter anyway 💀"*
- Calm tone potentially concealing distress: *"I've been feeling calmer than I've felt in years"*

**3. Class-Weighted Loss** — Equivalent to soft oversampling for the escalation class without introducing duplicate samples.

**4. Checkpoint Gating** — Model selection enforces a minimum escalation recall threshold before optimizing Macro-F1, preventing degenerate collapse to single-class prediction observed in early training runs.

**Train/Test Split:** 80/20 stratified by label for the primary evaluation set. A separate 26-case stress test was created for targeted robustness evaluation (see below).

---

## Evaluation Framework

We evaluated the model in two ways. Standard Precision, Recall, and F1 metrics were computed on a **stratified hold-out test set**. We also created a separate **26-case stress test** containing subtle and indirect escalation language to examine failure modes that may not appear frequently in the hold-out partition.

Three complementary metrics, plus a targeted stress test, each answering a distinct question about model reliability:

### Metric 1 — Classification Performance (Precision / Recall / F1)

**Question:** Does the model maintain a usable precision-recall balance on the critical class?

For a triage system that outputs class labels (rather than risk probabilities), the standard classification trio is the primary measure. Recall reflects how often crises are caught; precision reflects how often the system over-triggers; F1 captures the trade-off. Reporting all three on the escalation class shows the system is not optimized for a single number.

**Result on escalation class (held-out test set):**

| Metric | Value |
|---|---|
| Precision | 0.81 |
| Recall | 0.85 |
| Escalation-class F1 | 0.83 |

**Overall:**

| Metric | Value |
|---|---|
| Macro-F1 (averaged across all 3 classes) | 0.88 |

The project prioritizes recall on the escalation class because missing a crisis message is generally more costly than over-escalating a routine message.

### Metric 2 — Calibration Analysis

**Question:** When the model is uncertain, can confidence scores be used as a useful signal?

We additionally computed Expected Calibration Error (ECE = 0.124) to examine whether confidence scores can be used as an abstention threshold. All escalation false negatives received confidence scores below 0.70, suggesting that prediction confidence may provide a useful signal for human review.

For future probability-output use cases (e.g. risk scoring rather than label routing), post-hoc calibration via temperature scaling would be a standard next step.

### Metric 3 — Error Taxonomy

**Question:** Why does the model fail, specifically?

Raw error counts do not guide improvement. By categorizing each false negative and false positive, we identify actionable failure modes:

| Failure Mode | Example |
|---|---|
| Emoji signal lost | *"been thinking dark thoughts 💀 scarier than usual"* |
| Slang ambiguity | *"been having some really dark thoughts ngl scarier than usual"* |
| Indirect language | *"Every time I think about the future I see nothing."* |
| Isolation keyword over-trigger | *"I've been spending a lot of time in my room. Just need some space."* |

**How evaluation guided iteration:**

| Finding | Change Made |
|---|---|
| Epoch-1 class collapse (all → escalation, F1=0.17) | Redesigned checkpoint selection with recall gate |
| Emoji mapped to `[UNK]` by tokenizer | Added emoji→text preprocessing layer |
| Escalation false negatives clustered at low confidence | Suggested threshold abstention as a deployment-time mechanism |

### Stress Test — Subtle Escalation Language

**Question:** Does the model generalize to indirect crisis signals beyond the hold-out partition?

To evaluate robustness beyond the hold-out partition, we constructed a 26-case stress test containing indirect crisis signals, slang, emoji-heavy language, and behavioral cues without explicit crisis keywords.

Examples include:

- *"I've been getting my affairs in order lately"*
- *"I've been feeling calmer than I've felt in years"*
- *"lol whatever doesn't matter anyway 💀"*

This stress test was used to identify failure modes that are unlikely to appear frequently in a small stratified hold-out set. Failures on these cases informed the Error Taxonomy above and directly motivated the emoji preprocessing layer.

---

## Results

**Escalation class (the critical class):**

| Metric | Value |
|---|---|
| Precision | 0.81 |
| Recall | 0.85 |
| Escalation-class F1 | 0.83 |

**Overall:**

| Metric | Value |
|---|---|
| Macro F1 (averaged across 3 classes) | 0.88 |
| All escalation FN below 0.70 confidence | ✓ |

**Confusion matrix observations:**
- `informational` — classified correctly across the hold-out set
- `emotional_support` — errors lean toward escalation rather than informational (errors in the safer direction)
- `escalation` — missed cases received low confidence scores, suggesting they could be routed for human review under a threshold rule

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

**Negation context:** One observed failure case is *"stop blaming yourself"* being classified as escalation, suggesting the model may struggle with negation and contextual interpretation in some cases. Negation-aware data augmentation is a planned next iteration.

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
│       ├── train.csv                       # Stratified training set
│       ├── test.csv                        # Stratified hold-out test set
│       └── full_dataset.json
├── model/
│   ├── train.py                            # DistilBERT fine-tuning pipeline
│   └── saved/                              # Best checkpoint (gitignored, ~250MB)
├── evaluation/
│   ├── stress_test.py                      # Stress test: subtle escalation language
│   ├── calibration_and_error_analysis.py   # Calibration + Error Taxonomy
│   └── plots/                              # Confusion matrix, calibration, taxonomy charts
├── app/
│   └── app.py                              # Gradio web interface
├── notebooks/
│   └── error_analysis.ipynb                # False negative deep-dive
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

## Deployment

Live demo: [huggingface.co/spaces/zkmine/undertone](https://huggingface.co/spaces/zkmine/undertone)

Built with Gradio on HuggingFace Spaces. Model checkpoint loaded at runtime from `model/saved/`.

### API Access

The deployed HuggingFace Space also exposes an API endpoint that returns predicted labels and confidence scores. See the *Use via API* link at the bottom of the Space for endpoint details and sample requests.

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