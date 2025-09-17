import streamlit as st
import pandas as pd
import joblib
import shap
import google.generativeai as genai
from fpdf import FPDF
import matplotlib.pyplot as plt
import os
from sklearn.ensemble import RandomForestClassifier
from utils import get_db_engine, load_data_from_db, load_css

st.set_page_config(page_title="Risk Predictor", page_icon="🤖", layout="wide")
load_css("assets/style.css")

default_features = {
    'f1': 'quiz_avg', 'f2': 'assignment_submissions', 
    'f3': 'attendance_percentage', 'f4': 'lms_hours'
}
internal_feature_order = list(default_features.values())

for key in ['prediction_made', 'original_input', 'custom_model', 'custom_explainer', 
            'weights_valid', 'weights', 'selected_student_details', 'last_batch_explainer', 'feature_names']:
    if key not in st.session_state:
        if key == 'feature_names':
            st.session_state[key] = default_features.copy()
        elif key in ['prediction_made', 'weights_valid']:
            st.session_state[key] = False
        else:
            st.session_state[key] = None

engine = get_db_engine()
base_df_for_training = load_data_from_db(engine)

try:
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
    elite_model = joblib.load('app/elite_student_model.pkl')
    elite_explainer = joblib.load('app/elite_shap_explainer.pkl')
except Exception as e:
    st.error(f"An error occurred during setup: {e}")
    st.stop()

def st_shap(plot, height=None):
    shap_html = f"<head>{shap.getjs()}</head><body>{plot.html()}</body>"
    st.components.v1.html(shap_html, height=height)

@st.cache_data
def convert_df_to_csv(df):
    return df.to_csv(index=False).encode('utf-8')

@st.cache_data
def generate_study_plan(student_data_dict, feature_names_dict):
    # --- PROMPT ENGINEERING MASTER UPGRADE ---
    prompt = f"""
    **Persona:** You are 'Advisor AI,' a world-class academic strategist from a top-tier university. Your approach is rooted in pedagogical science, motivational psychology, and data-driven insights. Your tone is always empathetic, clear, and empowering. You never sound robotic.

    **Context:** You are generating a personalized action plan for a university student flagged as 'At-Risk'. The goal is to provide concrete, actionable steps for immediate improvement.

    **Student's Data Profile:**
    - {feature_names_dict['f3']}: {student_data_dict['attendance_percentage']}%
    - {feature_names_dict['f1']}: {student_data_dict['quiz_avg']}%
    - {feature_names_dict['f2']}: {student_data_dict['assignment_submissions']} out of 10
    - {feature_names_dict['f4']}: {student_data_dict['lms_hours']} hours

    **Your Task (Follow these steps exactly):**
    1.  **Start with a positive and encouraging opening statement.** Acknowledge their situation without being alarming.
    2.  **Analyze the data to find the TOP 1 or 2 most critical areas for improvement.**
    3.  **Create a 3-Step Action Plan.** Each step must be a clear, actionable strategy focused on the critical areas.
    4.  **For each step, include:**
        - A **bolded title** (e.g., **Step 1: Master the Core Concepts**).
        - A "Goal:" explaining the desired outcome.
        - An "Action:" providing specific, concrete tasks the student can perform.
        - A "Rationale:" explaining *why* this action will help.
    5.  **End with a confident and supportive closing statement.** Reassure the student that improvement is achievable.

    **Output Format:** Use Markdown. Use bullet points for lists. Use bolding for titles and key phrases.
    """
    try:
        llm = genai.GenerativeModel('gemini-1.5-flash-latest')
        response = llm.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"An error occurred during AI plan generation: {e}"

def create_gauge_chart(value, min_val, max_val, label, filename):
    fig, ax = plt.subplots(figsize=(4, 0.8)); ax.set_xlim(min_val, max_val); ax.set_ylim(0, 1)
    ax.barh([0.5], [max_val - min_val], left=min_val, height=0.5, color='#e0e0e0')
    percent = (value - min_val) / (max_val - min_val) if (max_val - min_val) != 0 else 0
    color = '#d9534f' if percent < 0.4 else ('#f0ad4e' if percent < 0.7 else '#5cb85c')
    ax.barh([0.5], [value - min_val], left=min_val, height=0.5, color=color)
    ax.text(value, 0.5, f' {value}', va='center', ha='left' if value < max_val*0.9 else 'right', color='white' if value > max_val*0.1 else 'black', fontsize=12, weight='bold')
    ax.set_title(label, loc='left', pad=10); ax.axis('off')
    plt.savefig(filename, bbox_inches='tight', dpi=150, transparent=True); plt.close(fig)

class PDF(FPDF):
    def header(self):
        if os.path.exists('assets/logo.png'): self.image('assets/logo.png', x=10, y=8, w=33)
        self.set_font('DejaVu', 'B', 15); self.cell(80); self.cell(30, 10, 'Student Risk Analysis Report', 0, 0, 'C'); self.ln(20)
    def footer(self):
        self.set_y(-15); self.set_font('DejaVu', 'I', 8); self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def create_pdf_report(student_data, risk_status, shap_explanation, ai_plan, feature_names):
    pdf = PDF(); pdf.add_font('DejaVu', '', 'assets/DejaVuSans.ttf', uni=True); pdf.add_font('DejaVu', 'B', 'assets/DejaVuSans-Bold.ttf', uni=True); pdf.add_font('DejaVu', 'I', 'assets/DejaVuSans-Oblique.ttf', uni=True)
    pdf.set_font('DejaVu', '', 11); pdf.add_page()
    pdf.set_font('DejaVu', 'B', 12); pdf.cell(0, 10, '1. Student Input Data & Performance Metrics', 0, 1)
    data_dict = student_data.to_dict('records')[0]; ranges = {'attendance_percentage': 100, 'quiz_avg': 100, 'assignment_submissions': 10, 'lms_hours': 50}; chart_files = []
    if 'student_id' in data_dict: pdf.cell(0, 7, f"  - Student ID: {data_dict['student_id']}", 0, 1)
    internal_to_custom_mapping = {default_features[k]: feature_names[k] for k in default_features}
    for internal_name in internal_feature_order:
        if internal_name in data_dict:
            display_name = internal_to_custom_mapping.get(internal_name, internal_name.replace('_', ' ').title())
            val = data_dict[internal_name]; filename = f"{internal_name}_gauge.png"; create_gauge_chart(val, 0, ranges[internal_name], display_name, filename); chart_files.append(filename); pdf.image(filename, w=90); pdf.ln(1)
    pdf.ln(5); pdf.set_font('DejaVu', 'B', 12); pdf.cell(0, 10, '2. AI Prediction Conclusion', 0, 1); pdf.set_font('DejaVu', 'B', 14); pdf.cell(0, 7, f"  - Status: {risk_status}", 0, 1)
    pdf.ln(5); pdf.set_font('DejaVu', 'B', 12); pdf.cell(0, 10, '3. Reasoning Behind Prediction', 0, 1)
    try:
        shap_plot_path = 'shap_plot.png'
        plot_feature_names = [internal_to_custom_mapping.get(internal_name, internal_name) for internal_name in internal_feature_order]
        explanation_for_plot = shap.Explanation(shap_explanation.values, shap_explanation.base_values, data=shap_explanation.data, feature_names=plot_feature_names)
        fig = shap.plots.force(explanation_for_plot[0, :, 1], matplotlib=True, show=False); plt.savefig(shap_plot_path, bbox_inches='tight', dpi=150); plt.close(fig); pdf.image(shap_plot_path, w=180); chart_files.append(shap_plot_path)
    except Exception as e:
        pdf.set_font('DejaVu', 'I', 11); pdf.cell(0, 7, f"  - Could not generate SHAP plot: {e}", 0, 1)
    if ai_plan:
        pdf.add_page(); pdf.set_font('DejaVu', 'B', 12); pdf.cell(0, 10, '4. AI-Generated Action Plan', 0, 1); pdf.set_font('DejaVu', '', 11); pdf.multi_cell(0, 5, ai_plan)
    for f in chart_files:
        if os.path.exists(f): os.remove(f)
    return bytes(pdf.output(dest='S'))

@st.cache_data(show_spinner="Training custom AI model...")
def train_custom_model(weights, base_df):
    if base_df is None: return None, None
    df_copy = base_df.copy()
    df_copy['weighted_score'] = (df_copy[default_features['f3']] * weights['f3'] + df_copy[default_features['f1']] * weights['f1'] + df_copy[default_features['f2']] * (weights['f2'] * 10) + df_copy[default_features['f4']] * weights['f4'])
    at_risk_threshold = df_copy['weighted_score'].quantile(0.40)
    df_copy['custom_at_risk'] = (df_copy['weighted_score'] <= at_risk_threshold).astype(int)
    X = df_copy[internal_feature_order]; y = df_copy['custom_at_risk']
    if len(y.unique()) < 2: return None, None
    custom_model = RandomForestClassifier(n_estimators=50, random_state=42).fit(X, y)
    custom_explainer = shap.TreeExplainer(custom_model)
    return custom_model, custom_explainer

# --- Main Page Layout ---
st.title("🤖 Dynamic AI Risk Predictor")
st.divider()

st.sidebar.header("⚙️ Global AI Configuration")
with st.sidebar.expander("✏️ Customize Metrics"):
    st.markdown("Rename the four core metrics to match your course.")
    st.session_state.feature_names['f1'] = st.text_input("Metric 1 (e.g., Quizzes)", st.session_state.feature_names['f1'])
    st.session_state.feature_names['f2'] = st.text_input("Metric 2 (e.g., Assignments)", st.session_state.feature_names['f2'])
    st.session_state.feature_names['f3'] = st.text_input("Metric 3 (e.g., Attendance)", st.session_state.feature_names['f3'])
    st.session_state.feature_names['f4'] = st.text_input("Metric 4 (e.g., LMS/Labs)", st.session_state.feature_names['f4'])
with st.sidebar.expander("🔬 Configure Grading System", expanded=True):
    w_f1 = st.slider(f"{st.session_state.feature_names['f1']} Weight (%)", 0, 100, 40, key='w1'); w_f2 = st.slider(f"{st.session_state.feature_names['f2']} Weight (%)", 0, 100, 30, key='w2'); w_f3 = st.slider(f"{st.session_state.feature_names['f3']} Weight (%)", 0, 100, 10, key='w3'); w_f4 = st.slider(f"{st.session_state.feature_names['f4']} Weight (%)", 0, 100, 20, key='w4')
    total_weight = w_f1 + w_f2 + w_f3 + w_f4
    if total_weight != 100:
        st.sidebar.error(f"Total weight must be 100%. Current: {total_weight}%"); st.session_state.weights_valid = False
    else:
        st.sidebar.success("Weights are balanced."); st.session_state.weights_valid = True
        st.session_state.weights = {"f1": w_f1/100.0, "f2": w_f2/100.0, "f3": w_f3/100.0, "f4": w_f4/100.0}

tab1, tab2 = st.tabs(["Single Student Analysis", "Batch Upload & Predict"])

with tab1:
    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.header('📊 Enter Student Data')
        with st.form("prediction_form"):
            val_f1 = st.slider(f"Student {st.session_state.feature_names['f1']}", 0, 100, 78); val_f2 = st.slider(f"Student {st.session_state.feature_names['f2']}", 0, 10, 9); val_f3 = st.slider(f"Student {st.session_state.feature_names['f3']}", 0, 100, 85); val_f4 = st.slider(f"Student {st.session_state.feature_names['f4']}", 0, 50, 20)
            submit_button = st.form_submit_button(label='Analyze Student Risk')
        if submit_button:
            if st.session_state.weights_valid and base_df_for_training is not None:
                st.session_state.custom_model, st.session_state.custom_explainer = train_custom_model(st.session_state.weights, base_df_for_training)
                input_data_custom_names = {st.session_state.feature_names['f1']: [val_f1], st.session_state.feature_names['f2']: [val_f2], st.session_state.feature_names['f3']: [val_f3], st.session_state.feature_names['f4']: [val_f4]}
                reverse_mapping = {v: default_features[k] for k, v in st.session_state.feature_names.items()}
                standardized_input_df = pd.DataFrame(input_data_custom_names).rename(columns=reverse_mapping)
                st.session_state.original_input = standardized_input_df
                st.session_state.prediction_made = True
            elif not st.session_state.weights_valid: st.warning("Please ensure weights sum to 100% in the sidebar.")
            else: st.error("Base data for training not loaded.")
    with col2:
        if st.session_state.prediction_made:
            model_to_use = st.session_state.custom_model or elite_model; explainer_to_use = st.session_state.custom_explainer or elite_explainer
            original_df = st.session_state.original_input
            if model_to_use:
                prediction = model_to_use.predict(original_df); risk_status = 'AT-RISK' if prediction[0] == 1 else 'NOT AT-RISK'
                st.header("✨ Initial Prediction Analysis");
                if risk_status == 'AT-RISK': st.error(f'Conclusion: {risk_status}')
                else: st.success(f'Conclusion: {risk_status}')
                st.subheader("Reasoning"); 
                explanation = explainer_to_use(original_df[internal_feature_order]); 
                internal_to_custom_mapping = {default_features[k]: st.session_state.feature_names[k] for k in default_features}
                plot_feature_names = [internal_to_custom_mapping.get(internal_name, internal_name) for internal_name in internal_feature_order]
                explanation_for_plot = shap.Explanation(explanation.values, explanation.base_values, data=original_df[internal_feature_order].values, feature_names=plot_feature_names)
                st_shap(shap.plots.force(explanation_for_plot[0, :, 1])); st.divider()
                st.header("🔬 Intervention Planner (What-If)"); what_if_f1 = st.slider(f"Hypothetical {st.session_state.feature_names['f1']}", 0, 100, int(original_df[default_features['f1']].iloc[0])); what_if_f2 = st.slider(f"Hypothetical {st.session_state.feature_names['f2']}", 0, 10, int(original_df[default_features['f2']].iloc[0])); what_if_f3 = st.slider(f"Hypothetical {st.session_state.feature_names['f3']}", 0, 100, int(original_df[default_features['f3']].iloc[0])); what_if_f4 = st.slider(f"Hypothetical {st.session_state.feature_names['f4']}", 0, 50, int(original_df[default_features['f4']].iloc[0]))
                hypothetical_df = pd.DataFrame({default_features['f1']: [what_if_f1], default_features['f2']: [what_if_f2], default_features['f3']: [what_if_f3], default_features['f4']: [what_if_f4]})
                hypothetical_df_ordered = hypothetical_df[internal_feature_order]
                hypo_prediction = model_to_use.predict(hypothetical_df_ordered); hypo_risk_status = 'AT-RISK' if hypo_prediction[0] == 1 else 'NOT AT-RISK'
                st.subheader("💡 Hypothetical Outcome")
                if hypo_risk_status == 'AT-RISK': st.warning(f'Conclusion: Still {hypo_risk_status}')
                else: st.info(f'Conclusion: Now {hypo_risk_status}')
                ai_plan = "";
                if risk_status == 'AT-RISK':
                    st.divider(); st.header("📝 Personalized Action Plan (AI-Generated)");
                    with st.spinner("AI Advisor is drafting a plan..."):
                        student_data_dict = original_df.iloc[0].to_dict()
                        ai_plan = generate_study_plan(student_data_dict, st.session_state.feature_names); st.markdown(ai_plan)
                st.divider(); st.header("📄 Download Report"); pdf_data = create_pdf_report(original_df, risk_status, explanation, ai_plan, st.session_state.feature_names);
                if pdf_data: st.download_button(label="📥 Generate PDF Report", data=pdf_data, file_name=f"student_risk_report.pdf", mime="application/pdf")
            else: st.error("Custom model could not be trained. Adjust weights.")
        else: st.info("Configure metrics & weights in the sidebar, enter student data, and click 'Analyze'.")

with tab2:
    st.header("📤 Batch Upload & Predict")
    if st.session_state.get('weights_valid'):
        st.info("Using the custom grading system defined in the sidebar.", icon="🔬")
        model_to_use, explainer_to_use = train_custom_model(st.session_state.weights, base_df_for_training)
    else:
        st.info("Using the default 'Elite' model. Configure weights in the sidebar for a custom analysis.", icon="ℹ️")
        model_to_use, explainer_to_use = elite_model, elite_explainer
    if not model_to_use: st.error("Could not train custom model. Using default."); model_to_use, explainer_to_use = elite_model, elite_explainer
    st.session_state.last_batch_explainer = explainer_to_use
    
    required_columns_list = ['student_id'] + list(st.session_state.feature_names.values())
    st.markdown(f"**Required columns:** `{', '.join(required_columns_list)}`")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv", key="batch_uploader")
    if uploaded_file is not None and model_to_use:
        roster_df = pd.read_csv(uploaded_file)
        if all(col in roster_df.columns for col in required_columns_list):
            reverse_mapping = {v: default_features[k] for k, v in st.session_state.feature_names.items()}
            standardized_roster_df = roster_df.rename(columns=reverse_mapping)
            with st.spinner("Analyzing student roster..."):
                roster_features = standardized_roster_df[internal_feature_order]
                predictions = model_to_use.predict(roster_features)
                roster_df['risk_prediction'] = ['AT-RISK' if p == 1 else 'NOT AT-RISK' for p in predictions]
            st.subheader("Prediction Results")
            for index, row in roster_df.iterrows():
                st.divider(); col1, col2, col3 = st.columns([1, 2, 1])
                with col1: st.metric("Student ID", str(row.get('student_id', 'N/A')))
                with col2:
                    if row['risk_prediction'] == 'AT-RISK': st.error(f"**Prediction:** {row['risk_prediction']}")
                    else: st.success(f"**Prediction:** {row['risk_prediction']}")
                with col3:
                    if st.button("🔍 View Details", key=f"details_{index}"):
                        st.session_state.selected_student_details = row.to_dict()
        else: st.error(f"The uploaded CSV is missing one or more required columns.")
    
if st.session_state.selected_student_details:
    student_details = st.session_state.selected_student_details
    explainer_for_dialog = st.session_state.last_batch_explainer or elite_explainer
    if st.dialog("Detailed Student Analysis", dismissible=False):
        st.header(f"Analysis for Student ID: {student_details.get('student_id', 'N/A')}")
        
        reverse_mapping = {v: default_features[k] for k, v in st.session_state.feature_names.items()}
        # Create a new dict with standard keys for the model, from the custom-keyed student_details
        student_details_standardized = {reverse_mapping.get(k, k): v for k, v in student_details.items()}
        student_df_for_model = pd.DataFrame([student_details_standardized])
        student_features = student_df_for_model[internal_feature_order]

        risk_status = student_details['risk_prediction']
        st.subheader("Reasoning Behind Prediction"); 
        explanation = explainer_for_dialog(student_features); 
        internal_to_custom_mapping = {default_features[k]: st.session_state.feature_names[k] for k in default_features}
        plot_feature_names = [internal_to_custom_mapping.get(internal_name, internal_name) for internal_name in internal_feature_order]
        explanation_for_plot = shap.Explanation(explanation.values, explanation.base_values, data=student_features.values, feature_names=plot_feature_names)
        st_shap(shap.plots.force(explanation_for_plot[0, :, 1])); st.divider()
        ai_plan = ""
        if risk_status == 'AT-RISK':
            st.subheader("📝 Personalized Action Plan (AI-Generated)")
            with st.spinner("AI Advisor is drafting a plan..."):
                ai_plan = generate_study_plan(student_features.to_dict('records')[0], st.session_state.feature_names); st.markdown(ai_plan)
            st.divider()
        st.subheader("📄 Download Report");
        pdf_data = create_pdf_report(student_features, risk_status, explanation, ai_plan, st.session_state.feature_names);
        if pdf_data: st.download_button(label="📥 Download PDF Report",data=pdf_data,file_name=f"student_{student_details.get('student_id', 'N_A')}_report.pdf",mime="application/pdf",key=f"pdf_{student_details.get('student_id', 'N/A')}")
        if st.button("Close"):
            st.session_state.selected_student_details = None; st.rerun()