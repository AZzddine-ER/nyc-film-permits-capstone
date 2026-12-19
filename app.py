import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="NYC Film Permit Duration Predictor",
    page_icon="🎬",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("film_permit_model.joblib")

model = load_model()

st.title("🎬 NYC Film Permit Duration Predictor")
st.write(
    "Predict whether an NYC Mayor's Office of Media & Entertainment (MOME) film permit "
    "will require a **long-duration shoot (> 24 hours)** using only details available at submission."
)

st.info(
    "**Educational Project Disclaimer:** This application is an educational capstone project for CS383 "
    "and should not be used for actual medical, legal, financial, employment, or public-safety decisions."
)

st.subheader("Enter Permit Submission Details")

col1, col2 = st.columns(2)

with col1:
    borough = st.selectbox(
        "NYC Borough",
        ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
    )
    category = st.selectbox(
        "Production Category",
        [
            "Television", "Film", "Commercial", "Theater",
            "Still Photography", "Web", "Music Video",
            "Student", "Documentary", "Red Carpet/Premiere"
        ]
    )
    subcategoryname = st.text_input(
        "Production Sub-Category (e.g., Episodic Series, Feature, News, Unknown)",
        value="Episodic Series"
    ).strip().title() or "Unknown"
    eventtype = st.selectbox(
        "Permit Event Type",
        [
            "Shooting Permit",
            "Theater Load In And Load Outs",
            "Rigging Permit",
            "Dcwp/Dot/Parks/Fdnys"
        ]
    )

with col2:
    lead_time_days = st.number_input(
        "Advance Lead Time (Days before shoot starts)",
        min_value=0.0, max_value=365.0, value=7.0, step=0.5
    )
    zip_count = st.number_input(
        "Number of ZIP Codes Covered by Permit",
        min_value=1, max_value=25, value=1, step=1
    )
    month = st.slider(
        "Scheduled Start Month (1 = Jan, 12 = Dec)",
        min_value=1, max_value=12, value=6
    )
    weekday = st.selectbox(
        "Scheduled Start Day of Week",
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    )
    start_hour = st.slider(
        "Scheduled Start Hour (0–23)",
        min_value=0, max_value=23, value=7
    )

if st.button("Predict Shoot Duration", type="primary"):
    input_df = pd.DataFrame([{
        "borough": borough,
        "category": category,
        "subcategoryname": subcategoryname,
        "eventtype": eventtype,
        "lead_time_days": float(lead_time_days),
        "month": int(month),
        "weekday": weekday,
        "start_hour": int(start_hour),
        "zip_count": int(zip_count),
    }])

    prob_long = float(model.predict_proba(input_df)[0, 1])
    pred_long = int(model.predict(input_df)[0])

    st.divider()
    if pred_long == 1:
        st.warning(
            f"**Prediction: Long-Duration Shoot (> 24 Hours)**  \n"
            f"Estimated probability of lasting > 24 hours: **{prob_long:.1%}**"
        )
    else:
        st.success(
            f"**Prediction: Standard Shoot (≤ 24 Hours)**  \n"
            f"Estimated probability of lasting > 24 hours: **{prob_long:.1%}**"
        )
