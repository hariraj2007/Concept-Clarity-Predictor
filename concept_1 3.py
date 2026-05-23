import streamlit as st
import json
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch
import plotly.graph_objects as go
import pandas as pd
from typing import List, Dict, Tuple
import os

# Force offline mode
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

# Configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.25  # Lowered from 0.35 - scores of 0.4-0.5 indicate good similarity
DEFAULT_PROFESSOR_JSON = '{"subtopics": [""]}'


@st.cache_resource
def load_model():
    """Load model for offline use"""
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
        model = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True)
        return tokenizer, model
    except Exception as e:
        st.error(f"⚠️ Model not found! Download with: `python download_model_offline.py`\n\nError: {str(e)}")
        st.stop()


def mean_pooling(model_output, attention_mask):
    """Mean pooling for sentence embeddings"""
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def encode_text(texts, tokenizer, model):
    """Encode texts into embeddings"""
    if isinstance(texts, str):
        texts = [texts]

    encoded_input = tokenizer(texts, padding=True, truncation=True, return_tensors='pt', max_length=512)

    with torch.no_grad():
        model_output = model(**encoded_input)

    embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
    return torch.nn.functional.normalize(embeddings, p=2, dim=1).cpu().numpy()


def cosine_similarity(emb1, emb2):
    """Calculate cosine similarity"""
    return np.dot(emb1, emb2.T)


def validate_professor_input(prof_input: str) -> Tuple[bool, List[str], str]:
    """Validate professor JSON input"""
    try:
        prof_dict = json.loads(prof_input)
        if "subtopics" not in prof_dict:
            return False, [], 'JSON must contain "subtopics" key'

        subtopics = prof_dict["subtopics"]
        if not isinstance(subtopics, list) or len(subtopics) == 0:
            return False, [], '"subtopics" must be a non-empty list'

        if not all(isinstance(topic, str) for topic in subtopics):
            return False, [], 'All subtopics must be strings'

        return True, subtopics, ""
    except json.JSONDecodeError as e:
        return False, [], f'Invalid JSON: {str(e)}'
    except Exception as e:
        return False, [], f'Error: {str(e)}'


def calculate_metrics(response: str, topic_embeddings: np.ndarray, tokenizer, model, threshold: float):
    """Calculate comprehensive metrics"""
    stud_emb = encode_text(response, tokenizer, model)
    similarities = cosine_similarity(stud_emb, topic_embeddings)[0]

    max_sim = float(np.max(similarities))
    mean_sim = float(np.mean(similarities))
    median_sim = float(np.median(similarities))
    std_sim = float(np.std(similarities))

    word_count = len(response.split())
    length_penalty = min(word_count / 15, 1.0)

    # Multi-tier coverage - adjusted thresholds
    high_threshold = max(0.35, threshold + 0.1)  # Lowered from 0.4
    medium_threshold = threshold
    low_threshold = max(0.20, threshold - 0.05)  # More lenient

    coverage_high = float(np.sum(similarities > high_threshold) / len(similarities))
    coverage_medium = float(np.sum(similarities > medium_threshold) / len(similarities))
    coverage_low = float(np.sum(similarities > low_threshold) / len(similarities))
    coverage = (0.5 * coverage_high + 0.35 * coverage_medium + 0.15 * coverage_low)

    # Bonus for covering all topics at minimum level
    if np.all(similarities > low_threshold):
        coverage = min(1.0, coverage * 1.3)  # Increased bonus

    # Clarity score - adjusted to be more realistic
    # Scores of 0.4-0.5 similarity are actually quite good and should reflect higher clarity
    base_clarity = mean_sim

    # Scale up the clarity based on similarity ranges
    if mean_sim > 0.45:
        clarity_multiplier = 1.4  # Boost for good similarity
    elif mean_sim > 0.35:
        clarity_multiplier = 1.2
    elif mean_sim > 0.25:
        clarity_multiplier = 1.0
    else:
        clarity_multiplier = 0.7

    # Apply length penalty more gently
    if word_count < 10:
        length_factor = 0.5
    elif word_count < 20:
        length_factor = 0.75
    else:
        length_factor = 1.0

    clarity = base_clarity * clarity_multiplier * length_factor

    # Bonus for consistent high scores
    if mean_sim > 0.35 and std_sim < 0.15:
        clarity = min(0.98, clarity * 1.1)

    clarity = min(0.98, clarity)

    learning_gap = max(0, 1 - mean_sim)
    consistency = max(0, 1 - min(std_sim * 1.5, 1.0)) if std_sim <= 0.25 else max(0, 1 - (std_sim / 0.4))
    depth = min(0.98, (coverage * 0.5 + mean_sim * 0.4 + (1 - std_sim) * 0.1) * length_penalty)

    return {
        "Max Similarity": max_sim,
        "Mean Similarity": mean_sim,
        "Median Similarity": median_sim,
        "Std Similarity": std_sim,
        "Coverage": coverage,
        "Clarity": clarity,
        "Learning Gap": learning_gap,
        "Consistency": consistency,
        "Depth": depth,
        "Word Count": word_count,
        "Raw Similarities": similarities
    }


def calculate_per_subtopic_metrics(response: str, subtopics: List[str], topic_embeddings: np.ndarray,
                                   tokenizer, model, threshold: float):
    """Calculate metrics for each subtopic"""
    stud_emb = encode_text(response, tokenizer, model)
    similarities = cosine_similarity(stud_emb, topic_embeddings)[0]

    word_count = len(response.split())
    length_penalty = min(word_count / 15, 1.0)
    mean_sim = np.mean(similarities)

    per_topic_metrics = {}

    for i, subtopic in enumerate(subtopics):
        sim = similarities[i]

        # Coverage - adjusted thresholds
        if sim > 0.45:
            coverage = 1.0
        elif sim > 0.35:
            coverage = 0.8 + (sim - 0.35) / (0.45 - 0.35) * 0.2
        elif sim > threshold:
            coverage = 0.6 + (sim - threshold) / (0.35 - threshold) * 0.2
        elif sim > 0.20:
            coverage = 0.3 + (sim - 0.20) / (threshold - 0.20) * 0.3
        else:
            coverage = sim / 0.20 * 0.3

        # Clarity - more realistic scoring
        if sim < 0.20:
            clarity = 0.0
        elif sim < 0.30:
            clarity = 0.4 * length_penalty
        elif sim < 0.40:
            clarity = 0.6 * length_penalty
        elif sim < 0.50:
            clarity = 0.8 * length_penalty
        else:
            clarity = min(0.98, sim * length_penalty * 1.2)

        learning_gap = max(0, 1 - sim)
        deviation = abs(sim - mean_sim)
        consistency = max(0, 1 - min(deviation * 1.5, 1.0))
        depth = min(0.95, (coverage * 0.5 + sim * 0.4 + consistency * 0.1) * length_penalty)

        per_topic_metrics[subtopic] = {
            "Similarity": sim,
            "Clarity": clarity,
            "Coverage": coverage,
            "Depth": depth,
            "Learning Gap": learning_gap,
            "Consistency": consistency
        }

    return per_topic_metrics


def create_metrics_line_plot(metrics: Dict) -> go.Figure:
    """Create line plot for overall metrics"""
    metric_names = ["Clarity", "Coverage", "Depth", "Consistency", "Mean Similarity", "Max Similarity"]
    metric_values = [metrics[m] for m in metric_names]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=metric_names, y=metric_values, mode="lines+markers",
        line=dict(width=3, color='#1f77b4'),
        marker=dict(size=12, color='#ff7f0e'),
        hovertemplate="<b>%{x}</b><br>Score: %{y:.3f}<extra></extra>"
    ))

    fig.update_layout(
        title="Student Performance Metrics",
        xaxis_title="Metrics", yaxis_title="Score (0–1)",
        yaxis=dict(range=[0, 1.05], gridcolor='lightgray'),
        template="plotly_white", hovermode="x unified", height=500
    )
    return fig


def create_multiline_keyword_plot(per_topic_metrics: Dict[str, Dict[str, float]]) -> go.Figure:
    """Create multi-line plot for per-keyword analysis"""
    parameters = ["Clarity", "Coverage", "Depth", "Consistency", "Similarity"]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22',
              '#17becf']

    fig = go.Figure()
    for idx, (subtopic, metrics) in enumerate(per_topic_metrics.items()):
        values = [metrics[param] for param in parameters]
        fig.add_trace(go.Scatter(
            x=parameters, y=values, mode="lines+markers", name=subtopic,
            line=dict(width=3, color=colors[idx % len(colors)]),
            marker=dict(size=10),
            hovertemplate=f"<b>{subtopic}</b><br>%{{x}}: %{{y:.3f}}<extra></extra>"
        ))

    fig.update_layout(
        title="Multi-Line Performance Analysis (Per Keyword/Subtopic)",
        xaxis_title="Performance Parameters", yaxis_title="Score (0–1)",
        yaxis=dict(range=[0, 1.05], gridcolor='lightgray'),
        template="plotly_white", hovermode="x unified",
        legend=dict(x=1.02, y=1, xanchor='left', yanchor='top', bgcolor='rgba(255,255,255,0.8)', bordercolor='gray',
                    borderwidth=1),
        height=600
    )
    return fig


def main():
    st.set_page_config(page_title="Concept Clarity Predictor", page_icon="🎯", layout="wide")
    st.title("🎯 Concept Clarity Predictor")
    st.markdown("Analyze student understanding using semantic similarity")

    tokenizer, model = load_model()

    with st.sidebar:
        st.header("⚙️ Configuration")
        similarity_threshold = st.slider("Similarity Threshold", 0.0, 1.0, SIMILARITY_THRESHOLD, 0.05)
        show_debug = st.checkbox("Show Debug Info", value=False)
        st.divider()
        st.success("✅ Offline mode")
        st.info(f"Model: `{MODEL_NAME}`")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📚 Professor's Topics")
        prof_input = st.text_area("Enter subtopics as JSON", value=DEFAULT_PROFESSOR_JSON, height=150,
                                  help='Format: {"subtopics": ["topic1", "topic2"]}')

    with col2:
        st.subheader("ℹ️ Instructions")
        st.markdown("1. Define subtopics in JSON\n2. Enter student response\n3. Click Predict\n4. Review results")

    st.divider()
    st.subheader("✍️ Student Response")
    student_response = st.text_area("Enter response:", height=200, placeholder="Student's answer...")

    st.divider()

    if st.button("🔍 Predict", type="primary", use_container_width=True):
        is_valid, subtopics, error_msg = validate_professor_input(prof_input)
        if not is_valid:
            st.error(f"❌ {error_msg}")
            st.stop()

        if not student_response.strip():
            st.error("❌ Student response cannot be empty")
            st.stop()

        with st.spinner("Analyzing..."):
            topic_embeddings = encode_text(subtopics, tokenizer, model)
            metrics = calculate_metrics(student_response, topic_embeddings, tokenizer, model, similarity_threshold)
            per_topic_metrics = calculate_per_subtopic_metrics(response=student_response, subtopics=subtopics,
                                                               topic_embeddings=topic_embeddings, tokenizer=tokenizer,
                                                               model=model, threshold=similarity_threshold)

        st.success("✅ Analysis Complete!")

        # Summary
        st.subheader("📊 Summary Metrics")
        metrics_df = pd.DataFrame({
            "Metric": ["Clarity", "Coverage", "Depth", "Mean Similarity", "Learning Gap", "Consistency", "Word Count"],
            "Score": [f"{metrics['Clarity']:.3f}", f"{metrics['Coverage']:.1%}", f"{metrics['Depth']:.3f}",
                      f"{metrics['Mean Similarity']:.3f}", f"{metrics['Learning Gap']:.3f}",
                      f"{metrics['Consistency']:.3f}", f"{metrics['Word Count']}"]
        })
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        st.divider()

        # Visualizations
        tab1, tab2, tab3 = st.tabs(["📈 Performance Metrics", "🔀 Multi-Line Analysis", "📋 Details"])

        with tab1:
            st.markdown("### Student Performance Metrics")
            st.plotly_chart(create_metrics_line_plot(metrics), use_container_width=True)

        with tab2:
            st.markdown("### Multi-Line Performance Analysis")
            st.info("Each line represents a keyword/subtopic across all parameters")
            st.plotly_chart(create_multiline_keyword_plot(per_topic_metrics), use_container_width=True)

            with st.expander("📊 View Data Table"):
                multiline_data = [{"Subtopic": topic, **{k: f"{v:.3f}" for k, v in vals.items()}}
                                  for topic, vals in per_topic_metrics.items()]
                st.dataframe(pd.DataFrame(multiline_data), use_container_width=True, hide_index=True)

        with tab3:
            st.markdown("### Similarity and Score Table")
            detail_df = pd.DataFrame({
                "Subtopic": subtopics,
                "Score": np.round(metrics["Raw Similarities"], 4)
            })
            st.dataframe(detail_df, use_container_width=True, hide_index=True)

            # Performance insights
            topic_avg_scores = {
                topic: np.mean([vals[p] for p in ["Similarity", "Clarity", "Coverage", "Depth", "Consistency"]])
                for topic, vals in per_topic_metrics.items()}
            best_topic = max(topic_avg_scores, key=topic_avg_scores.get)
            worst_topic = min(topic_avg_scores, key=topic_avg_scores.get)

            col_a, col_b = st.columns(2)
            with col_a:
                st.success(f"**Best:** {best_topic} ({topic_avg_scores[best_topic]:.3f})")
            with col_b:
                st.warning(f"**Needs Work:** {worst_topic} ({topic_avg_scores[worst_topic]:.3f})")

        if show_debug:
            st.divider()
            st.subheader("🔧 Debug Info")
            with st.expander("Raw Metrics"):
                st.json({k: v for k, v in metrics.items() if k != "Raw Similarities"})
            with st.expander("Per-Topic Metrics"):
                st.json(per_topic_metrics)


if __name__ == "__main__":
    main()