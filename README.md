# 🎯 Concept Clarity Predictor

A Streamlit application that evaluates student understanding of academic topics using semantic similarity. It compares a student's free-text response against a professor-defined list of subtopics and generates detailed performance metrics and visualizations.

---

## Features

- **Semantic similarity analysis** using a local sentence-transformer model
- **Multi-dimensional scoring**: Clarity, Coverage, Depth, Consistency, Learning Gap
- **Per-subtopic breakdown** to identify exactly which concepts a student understands or struggles with
- **Interactive visualizations** powered by Plotly
- **Fully offline** — no internet connection required after model download

---

## Requirements

- Python 3.8+
- pip packages (see [Installation](#installation))
- The `sentence-transformers/all-MiniLM-L6-v2` model downloaded locally

---

## Installation

**1. Clone the repository**

```bash
git clone <your-repo-url>
cd concept-clarity-predictor
```

**2. Install dependencies**

```bash
pip install streamlit transformers torch plotly pandas numpy
```

**3. Download the model** (one-time setup, requires internet)

```bash
python download_model_offline.py
```

> After this step, the app runs entirely offline.

---

## Usage

```bash
streamlit run concept_1_2.py
```

Then open `http://localhost:8501` in your browser.

### Steps

1. **Define subtopics** — Enter the professor's topics as a JSON object in the sidebar:
   ```json
   {"subtopics": ["Newton's laws", "gravitational force", "momentum"]}
   ```
2. **Enter the student response** — Paste or type the student's free-text answer.
3. **Click Predict** — The app analyzes the response and generates scores.
4. **Review results** — Explore the summary table, performance charts, and per-subtopic breakdown.

---

## Metrics Explained

| Metric | Description |
|---|---|
| **Clarity** | How clearly the response addresses the topics (scaled by response length) |
| **Coverage** | Proportion of subtopics addressed above the similarity threshold |
| **Depth** | Combined measure of coverage, similarity, and consistency |
| **Consistency** | How evenly the student covers all subtopics (low variance = higher score) |
| **Learning Gap** | `1 - Mean Similarity`; higher means more room for improvement |
| **Mean / Max Similarity** | Raw cosine similarity scores between the response and topic embeddings |

Scores range from **0.0 to 1.0** (higher is better, except Learning Gap).

---

## Configuration

The sidebar exposes a **Similarity Threshold** slider (default: `0.25`). Raising this makes the scoring stricter; lowering it makes coverage easier to achieve.

A **Debug Info** toggle reveals raw metric values and per-topic JSON for inspection.

---

## Project Structure

```
.
├── concept_1_2.py              # Main Streamlit application
├── download_model_offline.py   # Script to pre-download the HuggingFace model
└── README.md
```

---

## How It Works

1. Both the professor's subtopics and the student's response are encoded into vector embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
2. Cosine similarity is computed between the student embedding and each subtopic embedding.
3. The similarity scores feed into the multi-dimensional metrics using weighted formulas and length penalties.
4. Results are displayed as tables and interactive Plotly charts.

---

## Notes

- The model runs in **offline mode** (`HF_HUB_OFFLINE=1`). The app will not start if the model files are missing — run `download_model_offline.py` first.
- Short responses (under ~15 words) are penalized via a length factor to avoid artificially high scores for minimal answers.
- Similarity scores of **0.4–0.5** represent strong semantic alignment for this model and domain.
