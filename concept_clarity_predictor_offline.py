import streamlit as st
import json
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch
import plotly.graph_objects as go
import plotly.express as px  # Added for color mapping
import pandas as pd
from typing import List, Dict, Tuple
import os

# Force offline mode
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

# ========== CONFIGURATION ==========
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.35
DEFAULT_PROFESSOR_JSON = '{"subtopics": [""]}'


# ========== CACHED RESOURCES ==========
@st.cache_resource
def load_model():
    """Load model directly using transformers (fully offline)"""
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
        model = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True)
        return tokenizer, model
    except Exception as e:
        st.error(f"""
        ⚠️ **Model not found in cache!**

        Please download the model first while connected to internet:

        ```bash
        python download_model_offline.py
        ```

        Error: {str(e)}
        """)
        st.stop()


def mean_pooling(model_output, attention_mask):
    """Mean pooling to get sentence embeddings"""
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
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

    return embeddings.cpu().numpy()


def cosine_similarity(emb1, emb2):
    """Calculate cosine similarity"""
    return np.dot(emb1, emb2.T)


# ========== HELPER FUNCTIONS ==========
def validate_professor_input(prof_input: str) -> Tuple[bool, List[str], str]:
    """Validate professor JSON input"""
    try:
        prof_dict = json.loads(prof_input)

        if "subtopics" not in prof_dict:
            return False, [], 'JSON must contain "subtopics" key'

        subtopics = prof_dict["subtopics"]

        if not isinstance(subtopics, list):
            return False, [], '"subtopics" must be a list'

        if len(subtopics) == 0:
            return False, [], '"subtopics" list cannot be empty'

        if not all(isinstance(topic, str) for topic in subtopics):
            return False, [], 'All subtopics must be strings'

        return True, subtopics, ""

    except json.JSONDecodeError as e:
        return False, [], f'Invalid JSON format: {str(e)}'
    except Exception as e:
        return False, [], f'Error parsing input: {str(e)}'


def calculate_student_metrics(
        response: str,
        topic_embeddings: np.ndarray,
        tokenizer,
        model,
        threshold: float = SIMILARITY_THRESHOLD
) -> Dict[str, float]:
    """Calculate comprehensive metrics for a student response"""

    stud_emb = encode_text(response, tokenizer, model)
    similarities = cosine_similarity(stud_emb, topic_embeddings)[0]

    max_sim = float(np.max(similarities))
    mean_sim = float(np.mean(similarities))
    median_sim = float(np.median(similarities))
    std_sim = float(np.std(similarities))

    # Response length factor (improved)
    word_count = len(response.split())
    length_penalty = min(word_count / 15, 1.0)  # Lowered from 20 to 15

    # IMPROVED Coverage calculation
    # Use adaptive thresholds based on the actual similarity distribution
    high_threshold = max(0.4, threshold + 0.1)  # Adaptive high threshold
    medium_threshold = threshold  # Use the base threshold
    low_threshold = max(0.25, threshold - 0.1)  # Adaptive low threshold

    # Multi-tier coverage
    coverage_high = float(np.sum(similarities > high_threshold) / len(similarities))
    coverage_medium = float(np.sum(similarities > medium_threshold) / len(similarities))
    coverage_low = float(np.sum(similarities > low_threshold) / len(similarities))

    # Weighted coverage (more forgiving)
    coverage = (0.5 * coverage_high + 0.3 * coverage_medium + 0.2 * coverage_low)

    # Bonus: If all topics have at least minimum similarity, boost coverage
    if np.all(similarities > low_threshold):
        coverage = min(1.0, coverage * 1.2)  # 20% bonus

    # IMPROVED Clarity score (less harsh penalties)
    base_clarity = mean_sim

    # Apply length penalty more gently
    if word_count < 10:
        clarity = base_clarity * 0.3
    elif word_count < 20:
        clarity = base_clarity * 0.6
    elif word_count < 30:
        clarity = base_clarity * 0.8
    else:
        clarity = base_clarity * 1.0

    # Bonus for consistent high scores across all topics
    if mean_sim > 0.4 and std_sim < 0.15:
        clarity = min(0.98, clarity * 1.15)

    # Cap clarity
    clarity = min(0.98, clarity)

    learning_gap = max(0, 1 - mean_sim)

    # IMPROVED Consistency (less penalty for natural variation)
    if std_sim > 0.25:
        consistency = max(0, 1 - (std_sim / 0.4))  # More forgiving
    else:
        consistency = 1 - min(std_sim * 1.5, 1.0)  # Reduced from 2.0

    # IMPROVED Depth calculation
    depth = (coverage * 0.5 + mean_sim * 0.4 + (1 - std_sim) * 0.1) * length_penalty
    depth = min(0.98, depth)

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


def calculate_per_subtopic_metrics(
        response: str,
        subtopics: List[str],
        topic_embeddings: np.ndarray,
        tokenizer,
        model,
        threshold: float = SIMILARITY_THRESHOLD
) -> Dict[str, Dict[str, float]]:
    """Calculate metrics for each subtopic individually"""

    stud_emb = encode_text(response, tokenizer, model)
    similarities = cosine_similarity(stud_emb, topic_embeddings)[0]

    word_count = len(response.split())
    length_penalty = min(word_count / 15, 1.0)  # Lowered from 20

    per_topic_metrics = {}

    for i, subtopic in enumerate(subtopics):
        sim = similarities[i]

        # IMPROVED Coverage (more lenient)
        if sim > 0.5:
            coverage = 1.0
        elif sim > threshold:
            coverage = 0.7 + (sim - threshold) / (0.5 - threshold) * 0.3
        elif sim > threshold - 0.1:
            coverage = 0.4 + (sim - (threshold - 0.1)) / 0.1 * 0.3
        else:
            coverage = sim / threshold * 0.4

        # IMPROVED Clarity calculation (less harsh)
        if sim < 0.25:
            clarity = 0.0
        elif sim < 0.35:
            clarity = 0.3 * length_penalty
        elif sim < 0.45:
            clarity = 0.5 * length_penalty
        elif sim < 0.55:
            clarity = 0.7 * length_penalty
        elif sim < 0.65:
            clarity = 0.85 * length_penalty
        else:
            clarity = min(0.95, sim * length_penalty * 1.1)

        learning_gap = max(0, 1 - sim)

        # Consistency (based on how close to mean)
        mean_sim = np.mean(similarities)
        deviation = abs(sim - mean_sim)
        consistency = max(0, 1 - min(deviation * 1.5, 1.0))  # Reduced from 2.0

        # IMPROVED Depth
        depth = (coverage * 0.5 + sim * 0.4 + consistency * 0.1) * length_penalty
        depth = min(0.95, depth)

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
    """Create a single line plot showing all metrics for one student"""

    # Define the metrics to plot
    metric_names = ["Clarity", "Coverage", "Depth", "Consistency", "Mean Similarity", "Max Similarity"]
    metric_values = [metrics[m] for m in metric_names]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=metric_names,
        y=metric_values,
        mode="lines+markers",
        name="Student Metrics",
        line=dict(width=3, color='#1f77b4'),
        marker=dict(size=12, color='#ff7f0e'),
        hovertemplate="<b>%{x}</b><br>Score: %{y:.3f}<extra></extra>"
    ))

    fig.update_layout(
        title="Student Performance Metrics",
        xaxis_title="Metrics",
        yaxis_title="Score (0–1)",
        yaxis=dict(range=[0, 1.05], gridcolor='lightgray'),
        template="plotly_white",
        hovermode="x unified",
        height=500
    )

    return fig


def create_subtopic_pie_chart(subtopics: List[str], similarities: np.ndarray) -> go.Figure:
    """Create a pie chart showing subtopic contribution based on similarity"""

    # Normalize similarities to 0-1 range for color mapping
    if len(similarities) > 0 and (similarities.max() - similarities.min()) > 1e-9:
        norm_similarities = (similarities - similarities.min()) / (similarities.max() - similarities.min())
    else:
        norm_similarities = np.ones_like(similarities) * 0.5  # Default to middle if all same

    # Map normalized values to RdYlGn colorscale
    colorscale = px.colors.diverging.RdYlGn
    n_colors = len(colorscale)

    # Generate colors based on similarity values
    colors = []
    for norm_val in norm_similarities:
        idx = int(norm_val * (n_colors - 1))
        idx = min(idx, n_colors - 1)  # Ensure within bounds
        colors.append(colorscale[idx])

    fig = go.Figure(
        data=[go.Pie(
            labels=subtopics,
            values=similarities,
            hole=0.4,  # Donut chart
            textinfo='label+percent',
            textposition='auto',
            hovertemplate="<b>%{label}</b><br>Similarity: %{value:.3f}<br>Percentage: %{percent}<extra></extra>",
            marker=dict(
                colors=colors,  # Use pre-computed colors instead of colorscale
                line=dict(color='white', width=2)
            )
        )]
    )

    fig.update_layout(
        title="Subtopic Contribution Distribution",
        template="plotly_white",
        showlegend=True,
        height=500,
        legend=dict(
            orientation="v",
            yanchor="middle",
            y=0.5,
            xanchor="left",
            x=1.02
        )
    )

    return fig


def create_topic_wise_heatmap(per_topic_metrics: Dict[str, Dict[str, float]]) -> go.Figure:
    """Create a heatmap showing topic-wise performance across parameters"""

    # Extract topics and parameters
    topics = list(per_topic_metrics.keys())
    parameters = ["Similarity", "Clarity", "Coverage", "Depth", "Consistency", "Learning Gap"]

    # Create matrix of values
    z_data = []
    for topic in topics:
        row = [per_topic_metrics[topic][param] for param in parameters]
        z_data.append(row)

    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        x=parameters,
        y=topics,
        colorscale='RdYlGn',
        text=np.round(z_data, 3),
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Score"),
        hovertemplate="<b>Topic:</b> %{y}<br><b>Parameter:</b> %{x}<br><b>Score:</b> %{z:.3f}<extra></extra>"
    ))

    fig.update_layout(
        title="Topic-wise Performance Heatmap",
        xaxis_title="Performance Parameters",
        yaxis_title="Subtopics",
        template="plotly_white",
        height=max(400, len(topics) * 50),  # Dynamic height based on topics
        xaxis=dict(side='bottom')
    )

    return fig


def create_multiline_keyword_plot(per_topic_metrics: Dict[str, Dict[str, float]]) -> go.Figure:
    """
    Create a multi-line plot where each keyword/subtopic has its own line
    X-axis: Parameters (Clarity, Coverage, Depth, etc.)
    Y-axis: Score values
    """

    # Define parameters to plot
    parameters = ["Clarity", "Coverage", "Depth", "Consistency", "Similarity"]

    # Color palette for different keywords
    colors = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
    ]

    fig = go.Figure()

    # Add a line for each keyword/subtopic
    for idx, (subtopic, metrics) in enumerate(per_topic_metrics.items()):
        values = [metrics[param] for param in parameters]

        fig.add_trace(go.Scatter(
            x=parameters,
            y=values,
            mode="lines+markers",
            name=subtopic,
            line=dict(width=3, color=colors[idx % len(colors)]),
            marker=dict(size=10),
            hovertemplate=f"<b>{subtopic}</b><br>%{{x}}: %{{y:.3f}}<extra></extra>"
        ))

    fig.update_layout(
        title="Multi-Line Performance Analysis (Per Keyword/Subtopic)",
        xaxis_title="Performance Parameters",
        yaxis_title="Score (0–1)",
        yaxis=dict(range=[0, 1.05], gridcolor='lightgray'),
        template="plotly_white",
        hovermode="x unified",
        legend=dict(
            x=1.02,
            y=1,
            xanchor='left',
            yanchor='top',
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='gray',
            borderwidth=1
        ),
        height=600
    )

    return fig


def create_metrics_table(metrics: Dict) -> pd.DataFrame:
    """Create a summary table of metrics"""

    table_data = {
        "Metric": ["Clarity", "Coverage", "Depth", "Mean Similarity", "Learning Gap", "Consistency", "Word Count"],
        "Score": [
            f"{metrics['Clarity']:.3f}",
            f"{metrics['Coverage']:.1%}",
            f"{metrics['Depth']:.3f}",
            f"{metrics['Mean Similarity']:.3f}",
            f"{metrics['Learning Gap']:.3f}",
            f"{metrics['Consistency']:.3f}",
            f"{metrics['Word Count']}"
        ]
    }

    return pd.DataFrame(table_data)


# ========== STREAMLIT APP ==========
def main():
    st.set_page_config(page_title="Concept Clarity Predictor", page_icon="🎯", layout="wide")

    st.title("🎯 Concept Clarity Predictor")
    st.markdown("Analyze student understanding of course topics using semantic similarity")

    # Load model
    tokenizer, model = load_model()

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        similarity_threshold = st.slider(
            "Similarity Threshold for Coverage",
            min_value=0.0,
            max_value=1.0,
            value=SIMILARITY_THRESHOLD,
            step=0.05,
            help="Minimum similarity score to consider a topic 'covered'"
        )

        show_debug = st.checkbox("Show Debug Information", value=False)
        st.divider()
        st.markdown("### About")
        st.success("✅ Running in OFFLINE mode")
        st.info(f"Using model: `{MODEL_NAME}`")

    # Main content
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📚 Professor's Topics")
        prof_input = st.text_area(
            "Enter subtopics as JSON",
            value=DEFAULT_PROFESSOR_JSON,
            height=150,
            help='Format: {"subtopics": ["topic1", "topic2", "topic3"]}'
        )

    with col2:
        st.subheader("ℹ️ Instructions")
        st.markdown("""
Define course subtopics in JSON format 2. Enter student response below 3. Click Predict to analyze 4. Review metrics and visualizations
        """)

    st.divider()

    # Single Student Input
    st.subheader("✍️ Student Response")
    student_response = st.text_area(
        "Enter your response here:",
        height=200,
        placeholder="Type the student's answer to the question..."
    )

    st.divider()

    # Predict button
    if st.button("🔍 Predict", type="primary", use_container_width=True):

        # Validate professor input
        is_valid, subtopics, error_msg = validate_professor_input(prof_input)
        if not is_valid:
            st.error(f"❌ Professor JSON Error: {error_msg}")
            st.stop()

        # Validate student response
        if not student_response.strip():
            st.error("❌ Student response cannot be empty")
            st.stop()

        # Calculate embeddings
        with st.spinner("Calculating embeddings..."):
            topic_embeddings = encode_text(subtopics, tokenizer, model)

        # Calculate overall metrics
        metrics = calculate_student_metrics(student_response, topic_embeddings, tokenizer, model, similarity_threshold)

        # Calculate per-subtopic metrics
        per_topic_metrics = calculate_per_subtopic_metrics(
            student_response,
            subtopics,
            topic_embeddings,
            tokenizer,
            model,
            similarity_threshold
        )

        # Display results
        st.success("✅ Analysis Complete!")

        # Summary table
        st.subheader("📊 Summary Metrics")
        metrics_df = create_metrics_table(metrics)
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        st.divider()

        # Visualizations
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 Performance Metrics",
            "🥧 Subtopic Distribution",
            "🔀 Multi-Line Keyword Analysis",
            "🔥 Topic-wise Heatmap",
            "📋 Details"
        ])

        with tab1:
            st.markdown("### Student Performance Metrics (Line Plot)")
            fig_metrics = create_metrics_line_plot(metrics)
            st.plotly_chart(fig_metrics, use_container_width=True)

        with tab2:
            st.markdown("### 🥧 Subtopic Contribution (Pie Chart)")
            st.info("Shows the proportional contribution of each subtopic based on similarity scores")
            fig_pie = create_subtopic_pie_chart(subtopics, metrics["Raw Similarities"])
            st.plotly_chart(fig_pie, use_container_width=True)

            # Add similarity scores table
            with st.expander("📊 View Similarity Scores"):
                pie_data = pd.DataFrame({
                    "Subtopic": subtopics,
                    "Similarity": np.round(metrics["Raw Similarities"], 4),
                    "Percentage": np.round((metrics["Raw Similarities"] / np.sum(metrics["Raw Similarities"])) * 100, 2)
                })
                pie_data["Percentage"] = pie_data["Percentage"].astype(str) + "%"
                st.dataframe(pie_data, use_container_width=True, hide_index=True)

        with tab3:
            st.markdown("### 🌟 Multi-Line Performance Analysis (Per Keyword)")
            st.info("Each line represents a different keyword/subtopic showing its performance across all parameters")
            fig_multiline = create_multiline_keyword_plot(per_topic_metrics)
            st.plotly_chart(fig_multiline, use_container_width=True)

            # Optional: Show data table for this visualization
            with st.expander("📊 View Data Table"):
                multiline_data = []
                for subtopic, metric_values in per_topic_metrics.items():
                    row = {"Subtopic": subtopic}
                    row.update({k: f"{v:.3f}" for k, v in metric_values.items()})
                    multiline_data.append(row)
                df_multiline = pd.DataFrame(multiline_data)
                st.dataframe(df_multiline, use_container_width=True, hide_index=True)

        with tab4:
            st.markdown("### 🔥 Topic-wise Performance Heatmap")
            st.info("Color-coded heatmap showing each subtopic's performance across all parameters")
            fig_heatmap = create_topic_wise_heatmap(per_topic_metrics)
            st.plotly_chart(fig_heatmap, use_container_width=True)

            # Performance insights
            with st.expander("💡 Performance Insights"):
                # Find best and worst performing topics
                topic_avg_scores = {
                    topic: np.mean(
                        [metrics[param] for param in ["Similarity", "Clarity", "Coverage", "Depth", "Consistency"]])
                    for topic, metrics in per_topic_metrics.items()
                }
                best_topic = max(topic_avg_scores, key=topic_avg_scores.get)
                worst_topic = min(topic_avg_scores, key=topic_avg_scores.get)

                col_a, col_b = st.columns(2)
                with col_a:
                    st.success(f"**Best Topic:** {best_topic} (Avg: {topic_avg_scores[best_topic]:.3f})")
                with col_b:
                    st.warning(f"**Needs Improvement:** {worst_topic} (Avg: {topic_avg_scores[worst_topic]:.3f})")

        with tab5:
            st.markdown("### Detailed Per-Topic Similarities")
            detail_df = pd.DataFrame({
                "Topic": subtopics,
                "Similarity": np.round(metrics["Raw Similarities"], 4),
                "Above Threshold": metrics["Raw Similarities"] > similarity_threshold
            })
            st.dataframe(detail_df, use_container_width=True, hide_index=True)

        # Debug information
        if show_debug:
            st.divider()
            st.subheader("🔧 Debug Information")
            with st.expander("Raw Metrics Data"):
                debug_metrics = {k: v for k, v in metrics.items() if k != "Raw Similarities"}
                st.json(debug_metrics)

            with st.expander("Per-Topic Metrics Data"):
                st.json(per_topic_metrics)


if __name__ == "__main__":
    main()