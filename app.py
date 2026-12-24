"""Small results page: uv run streamlit run app.py"""

from pathlib import Path

import pandas as pd
import streamlit as st

R = Path("results")
st.set_page_config(page_title="Why people quit mental health apps", layout="wide")
st.title("What do low-star reviews of mental health apps complain about?")
st.info(
    "This describes app reviews. It does not diagnose, screen or advise anyone. Reviews come from "
    "people annoyed enough to post, so they cannot show why everyone else quit."
)
if not (R / "reasons.png").exists():
    st.error("No results yet. Run: uv run python -m app_quit_reasons.pipeline")
    st.stop()

st.header("The main reasons")
st.image(str(R / "reasons.png"), width=850)
st.header("By year")
st.image(str(R / "by_year.png"))
st.header("By app")
st.image(str(R / "by_app.png"), width=1000)
st.header("How far to trust the classifier")
st.write("Tested on 200 labelled reviews it had never seen. The labels were made by an AI.")
st.dataframe(pd.read_csv(R / "classifier_scores.csv").round(2), hide_index=True)
st.header("Topics the computer found by itself")
st.dataframe(pd.read_csv(R / "topics.csv"), hide_index=True)
st.caption("Data: MHARD, doi.org/10.5281/zenodo.22863690, CC BY 4.0")
