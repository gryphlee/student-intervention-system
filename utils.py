import streamlit as st
import pandas as pd
from sqlalchemy import create_engine, text

DB_FILE = "university.db"

def load_css(file_name):
    """Loads a CSS file and injects it into the Streamlit app."""
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

@st.cache_resource
def get_db_engine():
    """
    Returns a SQLAlchemy engine for the SQLite database.
    The @st.cache_resource decorator ensures we only create this connection once.
    """
    return create_engine(f"sqlite:///{DB_FILE}")

@st.cache_data
def load_data_from_db(_engine):
    """
    Loads the full student dataset from the database.
    The @st.cache_data decorator ensures we only run this query when needed.
    """
    try:
        with _engine.connect() as connection:
            df = pd.read_sql(text("SELECT * FROM students"), connection)
        
        # This column is used for display colors and filters
        df['at_risk_status'] = df['at_risk'].apply(lambda x: 'At-Risk' if x == 1 else 'Not At-Risk')
        return df
    except Exception as e:
        st.error(f"Error loading data from the database: {e}")
        return None