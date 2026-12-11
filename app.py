import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="FAIR AI | Bias Analysis",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- COLORS & DESIGN ----------------
BG = "#080F22"
CARD = "#111C38"
BLUE = "#69A7FF"
GREEN = "#65E3C5"
PINK = "#F078A5"
MUTED = "#91A3C9"
WHITE = "#F4F6FF"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080F22;
    color: #F4F6FF;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101D3D, #0B142C);
    border-right: 1px solid #293B68;
}

[data-testid="stSidebar"] * {
    color: #DCE6FF;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}

h1, h2, h3, p, label {
    color: #F4F6FF;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 4px;
    color: #F4F6FF;
}

.subtitle {
    color: #AAB9DB;
    font-size: 15px;
    margin-bottom: 22px;
}

.brand {
    text-align: center;
    padding: 18px 5px 28px;
}

.brand-icon {
    font-size: 56px;
    color: #78AEFF;
}

.brand-name {
    font-size: 29px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-top: 2px;
}

.brand-caption {
    font-size: 12px;
    color: #AAB9DB;
}

.card {
    background: linear-gradient(145deg, #17264A, #101A34);
    border: 1px solid #405787;
    border-radius: 22px;
    padding: 22px;
    min-height: 205px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.18);
    margin-bottom: 14px;
}

.card-title {
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 5px;
    color: #F4F6FF;
}

.card-subtitle {
    color: #AAB9DB;
    font-size: 13px;
    margin-bottom: 15px;
}

.metric-number {
    font-size: 43px;
    font-weight: 800;
    text-align: center;
    margin-top: 10px;
}

.metric-detail {
    text-align: center;
    color: #D5DDF2;
    font-size: 13px;
}

.blue { color: #78AEFF; }
.green { color: #65E3C5; }
.pink { color: #F078A5; }

.section-title {
    font-size: 21px;
    font-weight: 700;
    margin: 15px 0;
}

.robot-card {
    background: linear-gradient(140deg, #1B2B5C, #252D65);
    border: 1px solid #5668A5;
    border-radius: 24px;
    padding: 20px;
    min-height: 260px;
    display: flex;
    align-items: center;
    gap: 12px;
}

.robot {
    font-size: 95px;
    text-align: center;
}

.robot-text {
    background: #DCE5FF;
    color: #101A34;
    padding: 18px;
    border-radius: 24px;
    font-size: 15px;
    font-weight: 600;
    line-height: 1.7;
}

.takeaway {
    background: linear-gradient(110deg, #17264A, #202B5C);
    border: 1px solid #6177B6;
    border-radius: 22px;
    padding: 20px 24px;
    margin-top: 12px;
}

.takeaway-title {
    color: #78AEFF;
    font-size: 19px;
    font-weight: 800;
}

.takeaway-text {
    color: #E5EBFF;
    font-size: 14px;
    line-height: 1.7;
}

.person-row {
    display: flex;
    justify-content: center;
    gap: 12px;
    margin: 20px 0 8px;
}

.person {
    font-size: 29px;
}

div.stButton > button {
    background: #243D70;
    color: white;
    border: 1px solid #5876B4;
    border-radius: 12px;
    padding: 8px 18px;
}

div.stButton > button:hover {
    background: #34558E;
    border-color: #78AEFF;
    color: white;
}

.stRadio > div {
    gap: 10px;
}

hr {
    border-color: #293B68;
}

[data-testid="stFileUploader"] {
    background: #111C38;
    border: 1px dashed #526B9E;
    border-radius: 15px;
    padding: 10px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- DEMO DATA ----------------
def demo_data():
    return pd.DataFrame({
        "group": (
            ["Group A"] * 10 +
            ["Group B"] * 10
        ),
        "actual": (
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0] +
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
        ),
        "predicted": (
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0] +
            [1, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        )
    })


def normalize_label(value):
    value = str(value).strip().lower()

    if value in ["1", "1.0", "yes", "true", "positive", "qualified", "accepted"]:
        return 1

    if value in ["0", "0.0", "no", "false", "negative", "unqualified", "rejected"]:
        return 0

    raise ValueError(f"Unknown value: {value}")


def calculate(group_data):
    actual = group_data["actual"].astype(int)
    predicted = group_data["predicted"].astype(int)

    tp = int(((actual == 1) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())

    total = len(group_data)

    ppr = (tp + fp) / total * 100 if total else 0
    tpr = tp / (tp + fn) * 100 if (tp + fn) else 0
    fpr = fp / (fp + tn) * 100 if (fp + tn) else 0

    return {
        "total": total,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "ppr": ppr,
        "tpr": tpr,
        "fpr": fpr,
        "accepted": tp + fp,
        "rejected": fn + tn,
        "qualified": tp + fn,
        "unqualified": fp + tn
    }


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("""
    <div class="brand">
        <div class="brand-icon">⚖️</div>
        <div class="brand-name">FAIR AI</div>
        <div class="brand-caption">Analyze • Detect • Improve</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "About", "How It Works", "Tips"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("""
    <div style="text-align:center; padding:18px 8px;
                background:#142448; border-radius:25px;">
        <div style="font-size:27px;">✦</div>
        <div style="font-size:15px; line-height:1.8;">
            Towards<br>
            a fairer AI<br>
            for everyone ✦
        </div>
    </div>
    <div style="text-align:center; font-size:75px; margin-top:22px;">
        🤖
    </div>
    """, unsafe_allow_html=True)


# ---------------- DATA UPLOAD ----------------
if "data" not in st.session_state:
    st.session_state.data = demo_data()

if page == "Dashboard":
    st.markdown('<div class="main-title">Bias Analysis Results</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Let’s take a closer look at how your model performs across groups.</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload your CSV file",
        type=["csv"],
        help="Required columns: group, actual, predicted"
    )

    if uploaded_file is not None:
        try:
            new_data = pd.read_csv(uploaded_file)
            new_data.columns = [c.strip().lower() for c in new_data.columns]

            required = {"group", "actual", "predicted"}

            if not required.issubset(new_data.columns):
                st.error("Your CSV must contain: group, actual, predicted.")
            else:
                new_data["actual"] = new_data["actual"].apply(normalize_label)
                new_data["predicted"] = new_data["predicted"].apply(normalize_label)
                new_data["group"] = new_data["group"].astype(str).str.strip()

                if new_data.empty:
                    st.error("The CSV file has no data.")
                else:
                    st.session_state.data = new_data
                    st.success("Your data was uploaded successfully.")

        except Exception as e:
            st.error(f"Could not read this file: {e}")

    data = st.session_state.data
    groups = list(data["group"].dropna().unique())

    if len(groups) < 2:
        st.warning("Please upload data containing at least two groups.")
        st.stop()

    # Prefer the demo group names when available
    group_a = "Group A" if "Group A" in groups else groups[0]
    group_b = "Group B" if "Group B" in groups else groups[1]

    stats_a = calculate(data[data["group"] == group_a])
    stats_b = calculate(data[data["group"] == group_b])

    selected_group = st.radio(
        "Select group",
        [group_a, group_b],
        horizontal=True,
        label_visibility="collapsed"
    )

    selected_stats = stats_a if selected_group == group_a else stats_b

    st.markdown("---")

    # ---------------- METRIC CARDS ----------------
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">
                <span class="blue">▥</span> Positive Prediction Rate
            </div>
            <div class="card-subtitle">Percentage of people the model accepted</div>
            <div class="metric-number blue">{selected_stats['ppr']:.0f}%</div>
            <div class="metric-detail">
                {selected_stats['accepted']} out of {selected_stats['total']} accepted
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">
                <span class="green">●</span> True Positive Rate
            </div>
            <div class="card-subtitle">Found qualified people</div>
            <div class="person-row">
                <span class="person green">●</span>
                <span class="person green">●</span>
                <span class="person" style="color:#56688F;">●</span>
                <span class="person" style="color:#56688F;">●</span>
                <span class="person" style="color:#56688F;">●</span>
            </div>
            <div class="metric-number green">{selected_stats['tpr']:.0f}%</div>
            <div class="metric-detail">
                {selected_stats['tp']} out of {selected_stats['qualified']} qualified
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">
                <span class="pink">✕</span> False Positive Rate
            </div>
            <div class="card-subtitle">Accepted unqualified people</div>
            <div class="person-row">
                <span class="person pink">●</span>
                <span class="person pink">●</span>
                <span class="person pink">●</span>
                <span class="person pink">●</span>
                <span class="person pink">●</span>
            </div>
            <div class="metric-number pink">{selected_stats['fpr']:.0f}%</div>
            <div class="metric-detail">
                {selected_stats['fp']} out of {selected_stats['unqualified']} unqualified
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ---------------- CHART & ROBOT ----------------
    left, right = st.columns([1.25, 0.85])

    with left:
        st.markdown('<div class="section-title">⚖️ Group Comparison</div>', unsafe_allow_html=True)

        fig = go.Figure()

        metrics = ["Positive Prediction<br>Rate", "True Positive Rate", "False Positive Rate"]

        fig.add_trace(go.Bar(
            name=group_a,
            x=metrics,
            y=[stats_a["ppr"], stats_a["tpr"], stats_a["fpr"]],
            marker_color="#879BCB",
            text=[f"{stats_a['ppr']:.0f}%", f"{stats_a['tpr']:.0f}%", f"{stats_a['fpr']:.0f}%"],
            textposition="outside"
        ))

        fig.add_trace(go.Bar(
            name=group_b,
            x=metrics,
            y=[stats_b["ppr"], stats_b["tpr"], stats_b["fpr"]],
            marker_color="#4D9AFF",
            text=[f"{stats_b['ppr']:.0f}%", f"{stats_b['tpr']:.0f}%", f"{stats_b['fpr']:.0f}%"],
            textposition="outside"
        ))

        fig.update_layout(
            barmode="group",
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E8EEFF", size=12),
            yaxis=dict(
                range=[0, 115],
                ticksuffix="%",
                gridcolor="#293B5D",
                zerolinecolor="#293B5D"
            ),
            xaxis=dict(
                gridcolor="rgba(0,0,0,0)"
            ),
            legend=dict(
                orientation="h",
                y=1.15,
                x=0.55
            ),
            margin=dict(l=10, r=10, t=35, b=10)
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        if stats_b["tpr"] < stats_a["tpr"] or stats_b["fpr"] > stats_a["fpr"]:
            robot_message = (
                f"In {group_b}, the model found "
                f"{stats_b['tp']} qualified people out of "
                f"{stats_b['qualified']}, while accepting "
                f"{stats_b['fp']} unqualified people."
            )
        else:
            robot_message = (
                "The two groups show similar results in these metrics. "
                "Continue checking the data to understand model fairness."
            )

        st.markdown(f"""
        <div class="robot-card">
            <div class="robot">🤖</div>
            <div class="robot-text">{robot_message}</div>
        </div>
        """, unsafe_allow_html=True)

    # ---------------- TAKEAWAY ----------------
    st.markdown(f"""
    <div class="takeaway">
        <div class="takeaway-title">💡 Key Takeaway</div>
        <div class="takeaway-text">
            {group_b} has a TPR of {stats_b['tpr']:.0f}% compared with
            {stats_a['tpr']:.0f}% for {group_a}, and an FPR of
            {stats_b['fpr']:.0f}% compared with {stats_a['fpr']:.0f}%.
            These differences are signals that deserve investigation.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Note: Differences between groups can indicate potential bias, "
        "but they do not prove bias on their own. Sample size and context matter."
    )

    with st.expander("View detailed results"):
        details = pd.DataFrame([
            {"Group": group_a, **stats_a},
            {"Group": group_b, **stats_b}
        ])
        st.dataframe(details, use_container_width=True, hide_index=True)


# ---------------- ABOUT PAGE ----------------
elif page == "About":
    st.markdown('<div class="main-title">About FAIR AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Making artificial intelligence more fair and transparent.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="card">
        <h2>⚖️ What is FAIR AI?</h2>
        FAIR AI is an educational project designed to help people understand
        how artificial intelligence systems may treat different groups
        differently.

        The dashboard compares model predictions across groups and displays important fairness indicators.

<h3>Our goal</h3>
<p>To make AI decisions easier to understand, identify possible differences, and encourage responsible AI development.</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- HOW IT WORKS PAGE ----------------
elif page == "How It Works":
    st.markdown('<div class="main-title">How It Works</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Understand the three metrics used in the dashboard.</div>',
        unsafe_allow_html=True
    )

    explanations = [
        (
            "Positive Prediction Rate (PPR)",
            "The percentage of all people who were accepted by the model.",
            "Accepted people ÷ Total people × 100",
            BLUE
        ),
        (
            "True Positive Rate (TPR)",
            "The percentage of qualified people correctly identified by the model.",
            "True Positives ÷ All qualified people × 100",
            GREEN
        ),
        (
            "False Positive Rate (FPR)",
            "The percentage of unqualified people incorrectly accepted by the model.",
            "False Positives ÷ All unqualified people × 100",
            PINK
        )
    ]

    for title, description, formula, color in explanations:
        st.markdown(f"""
        <div class="card">
            <h3 style="color:{color};">{title}</h3>
            <p>{description}</p>
            <div style="background:#0B142C; padding:13px; border-radius:12px;
                        color:#DCE6FF; margin-top:12px;">
                <b>Formula:</b> {formula}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Understanding the results")

    st.markdown("""
    - **TP:** A qualified person correctly accepted.
    - **FN:** A qualified person incorrectly rejected.
    - **FP:** An unqualified person incorrectly accepted.
    - **TN:** An unqualified person correctly rejected.
    """)


# ---------------- TIPS PAGE ----------------
elif page == "Tips":
    st.markdown('<div class="main-title">Tips for Fairer AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Things to consider when evaluating an AI model.</div>',
        unsafe_allow_html=True
    )

    tips = [
        ("01", "Use representative data", "Make sure your dataset represents the groups being evaluated."),
        ("02", "Compare different groups", "Look at more than one metric before drawing conclusions."),
        ("03", "Check data quality", "Missing or incorrect information can affect model results."),
        ("04", "Investigate differences", "Large differences deserve further analysis."),
        ("05", "Keep humans involved", "AI results should be reviewed responsibly.")
    ]

    for number, title, description in tips:
        st.markdown(f"""
        <div class="card" style="min-height:120px;">
            <span style="color:#78AEFF; font-size:22px; font-weight:800;">
                {number}
            </span>
            <span style="font-size:18px; font-weight:700; margin-left:12px;">
                {title}
            </span>
            <p style="color:#AAB9DB; margin-top:10px;">{description}</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center; color:#7183AA; padding:25px 0 5px;
            font-size:12px;">
    FAIR AI • Analyze • Detect • Improve
</div>
""", unsafe_allow_html=True)
