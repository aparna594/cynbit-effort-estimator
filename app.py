import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="AI Project Effort Estimator",
    layout="centered"
)

st.title("AI Project Effort Estimator")

st.write(
    "Estimate software development effort, "
    "cost and duration using Machine Learning."
)

if not os.path.exists("models/effort_model.pkl"):
    st.error("Train the model first using python3 train.py")
    st.stop()

model = joblib.load("models/effort_model.pkl")

st.subheader("Project Details")

team_exp = st.number_input(
    "Team Experience (-1 = unknown)", -1, 4, 2
)

manager_exp = st.number_input(
    "Manager Experience (-1 = unknown)", -1, 7, 3
)

transactions = st.number_input(
    "Number of Transactions", min_value=1, value=100
)

entities = st.number_input(
    "Number of Entities", min_value=1, value=50
)

points = st.number_input(
    "Adjusted Function Points", min_value=1, value=200
)
language = st.selectbox(
    "Language Category",
    [1, 2, 3],
    format_func=lambda x: f"Language Category {x}"
)

st.subheader("Cost and Duration Assumptions")

rate = st.number_input(
    "Cost per person-hour (₹)", min_value=1, value=500
)

team_size = st.number_input(
    "Team Size", min_value=1, value=5
)

hours = st.number_input(
    "Working hours per person per month",
    min_value=1, value=160
)

if st.button("Estimate Project"):

    data = pd.DataFrame([{
        "TeamExp": team_exp,
        "ManagerExp": manager_exp,
        "Transactions": transactions,
        "Entities": entities,
        "PointsAjust": points,
        "Language": language
    }])

    data[["TeamExp", "ManagerExp"]] = (
        data[["TeamExp", "ManagerExp"]]
        .replace(-1, float("nan"))
    )

    effort = max(0, float(model.predict(data)[0]))

    cost = effort * rate
    duration = effort / (team_size * hours)

    st.success("Estimation completed!")

    st.metric("Estimated Effort", f"{effort:,.2f} hours")
    st.metric("Estimated Cost", f"₹{cost:,.2f}")
    st.metric("Estimated Duration", f"{duration:.2f} months")

    st.caption(
        "Cost and duration are approximate and depend "
        "on the entered staffing and rate assumptions."
    )
