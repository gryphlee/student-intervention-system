import streamlit as st
import pandas as pd
from utils import load_css, get_db_engine, load_data_from_db

st.set_page_config(page_title="Database Admin", page_icon="🔑", layout="wide")
load_css("assets/style.css")

st.title("🔑 Database Admin Panel")
st.markdown("Manage the application's core historical dataset.")

# --- Secure Password Protection ---
# It now ONLY checks for the password in your secrets file.
if 'admin_password' in st.secrets and st.secrets['admin_password']:
    password = st.text_input("Enter Admin Password", type="password")
    if password == st.secrets["ADMIN_PASSWORD"]:
        st.success("Access Granted")
        engine = get_db_engine()

        # --- Data Upload Section ---
        st.divider()
        st.header("Upload New Historical Data")
        uploaded_file = st.file_uploader("Upload student_data.csv format file", type="csv")
        if uploaded_file:
            new_df = pd.read_csv(uploaded_file)
            st.write("Preview of Uploaded Data:")
            st.dataframe(new_df.head())
            col1, col2 = st.columns(2)
            with col1:
                if st.button("APPEND to Existing Data", use_container_width=True):
                    try:
                        new_df.to_sql('students', engine, if_exists='append', index=False)
                        st.success("Successfully appended new data!"); st.cache_data.clear(); st.cache_resource.clear()
                    except Exception as e:
                        st.error(f"An error occurred: {e}")
            with col2:
                if st.button("REPLACE All Existing Data", type="primary", use_container_width=True):
                    try:
                        new_df.to_sql('students', engine, if_exists='replace', index=False)
                        st.success("Successfully replaced all data!"); st.cache_data.clear(); st.cache_resource.clear()
                    except Exception as e:
                        st.error(f"An error occurred: {e}")

        # --- Data Editor Section ---
        st.divider()
        st.header("View and Edit Current Database")
        df = load_data_from_db(engine)
        if df is not None:
            edited_df = st.data_editor(df, num_rows="dynamic")
            if st.button("Save Changes from Editor"):
                try:
                    edited_df.to_sql('students', engine, if_exists='replace', index=False)
                    st.success("Successfully saved changes!"); st.cache_data.clear(); st.cache_resource.clear()
                except Exception as e:
                    st.error(f"An error occurred while saving: {e}")
        else:
            st.warning("Could not load data to display.")

    elif password:
        st.error("Incorrect password.")
else:
    st.warning("Admin password is not configured in the application's secrets file.")