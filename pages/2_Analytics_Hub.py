import streamlit as st
import pandas as pd
import plotly.express as px
import google.generativeai as genai
from utils import load_css, get_db_engine, load_data_from_db

st.set_page_config(page_title="Analytics Hub", page_icon="📊", layout="wide")
load_css("assets/style.css")

try:
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
except Exception as e:
    st.error(f"AI configuration error: {e}")

engine = get_db_engine()
df = load_data_from_db(engine)
features = ['attendance_percentage', 'quiz_avg', 'assignment_submissions', 'lms_hours']

@st.cache_data
def generate_analytics_summary(filtered_df):
    num_students = len(filtered_df)
    if num_students == 0: return "No students in the current selection to analyze."
    at_risk_group = filtered_df[filtered_df['at_risk_status'] == 'At-Risk']
    not_at_risk_group = filtered_df[filtered_df['at_risk_status'] == 'Not At-Risk']
    num_at_risk = len(at_risk_group)
    avg_quiz_at_risk = at_risk_group['quiz_avg'].mean() if num_at_risk > 0 else 0
    num_not_at_risk = len(not_at_risk_group)
    avg_quiz_not_at_risk = not_at_risk_group['quiz_avg'].mean() if num_not_at_risk > 0 else 0
    prompt = f"""
    You are an expert data analyst. Analyze the following statistics for a selected group of students and provide a short, insightful, easy-to-understand summary in 2-3 bullet points.
    Focus on the meaning, not just the numbers.
    - Total students in selection: {num_students}
    - 'At-Risk' students: {num_at_risk}
    - 'Not At-Risk' students: {num_not_at_risk}
    - Avg quiz score of 'At-Risk' students: {avg_quiz_at_risk:.1f}
    - Avg quiz score of 'Not At-Risk' students: {avg_quiz_not_at_risk:.1f}
    What are the key takeaways?
    """
    try:
        llm = genai.GenerativeModel('gemini-1.5-flash-latest')
        response = llm.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"An error occurred during AI analysis: {e}"

if df is None:
    st.error("Could not load data from the database.")
else:
    st.title("📊 Interactive Analytics Hub")
    st.markdown("Use the controls to filter the student data and see real-time analysis.")
    st.sidebar.header("Dashboard Controls")
    risk_status_options = df['at_risk_status'].unique().tolist()
    selected_risk_status = st.sidebar.multiselect("Filter by Risk Status", options=risk_status_options, default=risk_status_options)
    quiz_score_range = st.sidebar.slider("Filter by Quiz Score Range", int(df['quiz_avg'].min()), int(df['quiz_avg'].max()), (int(df['quiz_avg'].min()), int(df['quiz_avg'].max())))
    filtered_df = df[(df['at_risk_status'].isin(selected_risk_status)) & (df['quiz_avg'].between(quiz_score_range[0], quiz_score_range[1]))]
    
    st.divider()
    
    col1, col2 = st.columns([1, 1.5])
    with col1:
        st.subheader("Filtered Snapshot")
        st.metric(label="Total Students in Selection", value=filtered_df.shape[0])
        st.metric(label="Students Flagged 'At-Risk'", value=filtered_df[filtered_df['at_risk_status'] == 'At-Risk'].shape[0])
    with col2:
        st.subheader("🤖 AI-Powered Analysis")
        with st.spinner("AI is analyzing the filtered data..."):
            summary = generate_analytics_summary(filtered_df)
            st.info(summary)
    
    st.divider()
    st.header("Interactive Data Visualizations")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribution of Key Metrics")
        metric_to_view = st.selectbox("Select Metric", options=features, format_func=lambda x: x.replace('_', ' ').title())
        fig_box = px.box(filtered_df, x='at_risk_status', y=metric_to_view, color='at_risk_status', title=f'Distribution of {metric_to_view.replace("_", " ").title()}')
        st.plotly_chart(fig_box, use_container_width=True)
    with col2:
        st.subheader("Correlations Between Metrics")
        x_axis = st.selectbox("Select X-Axis", options=features, index=1)
        y_axis = st.selectbox("Select Y-Axis", options=features, index=3)
        fig_scatter = px.scatter(filtered_df, x=x_axis, y=y_axis, color='at_risk_status', title=f'{x_axis.replace("_", " ").title()} vs. {y_axis.replace("_", " ").title()}', hover_data=['student_id'])
        st.plotly_chart(fig_scatter, use_container_width=True)