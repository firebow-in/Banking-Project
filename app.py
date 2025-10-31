import os
from io import BytesIO
import json
import pandas as pd
import streamlit as st
import joblib


@st.cache_resource(show_spinner=False)
def load_artifacts():
    model = None
    scaler = None
    optimal_threshold = 0.5  # Default fallback
    model_error = None
    scaler_error = None
    try:
        model = joblib.load("knn_model.joblib")
    except FileNotFoundError:
        model_error = "knn_model.joblib not found. Upload it to the app directory."
    except Exception as exc:
        model_error = f"Failed to load knn_model.joblib: {type(exc).__name__}: {exc}"
    try:
        scaler = joblib.load("scaler.joblib")
    except FileNotFoundError:
        scaler_error = "scaler.joblib not found. Upload it to the app directory."
    except Exception as exc:
        scaler_error = f"Failed to load scaler.joblib: {type(exc).__name__}: {exc}"
    # Load optimal threshold if available
    try:
        with open("threshold.json", "r") as f:
            threshold_info = json.load(f)
            optimal_threshold = threshold_info.get("optimal_threshold", 0.5)
    except FileNotFoundError:
        pass  # Use default 0.5
    except Exception:
        pass  # Use default 0.5
    return model, scaler, optimal_threshold, model_error, scaler_error


# Page Configuration
st.set_page_config(
    page_title="Credit Risk Predictor",
    layout="centered"
)

# Load artifacts
model, scaler, optimal_threshold, model_error, scaler_error = load_artifacts()

# Main UI - Centered Title
st.markdown(
    """
    <div style="text-align: center; margin-bottom: 2rem;">
        <h1 style="font-size: 2.5rem; font-weight: 600; margin-bottom: 0.5rem;">Credit Risk Predictor</h1>
        <p style="color: #666; font-size: 1.1rem;">Enter applicant details to predict loan default risk</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Error handling and file upload fallback
if model_error:
    st.warning(model_error)
if scaler_error:
    st.warning(scaler_error)

if model is None:
    uploaded_model = st.file_uploader("Upload knn_model.joblib", type=["joblib"], key="model_upload")
    if uploaded_model is not None:
        try:
            model = joblib.load(uploaded_model)
            st.success("Loaded model from uploaded file.")
        except Exception as exc:
            st.error(f"Could not load uploaded model: {type(exc).__name__}: {exc}")

if scaler is None:
    uploaded_scaler = st.file_uploader("Upload scaler.joblib", type=["joblib"], key="scaler_upload")
    if uploaded_scaler is not None:
        try:
            scaler = joblib.load(uploaded_scaler)
            st.success("Loaded scaler from uploaded file.")
        except Exception as exc:
            st.error(f"Could not load uploaded scaler: {type(exc).__name__}: {exc}")


# Minimal styling
st.markdown(
    """
    <style>
      /* Centered form styling */
      .stForm {
        max-width: 900px;
        margin: 0 auto;
      }
      
      /* Red predict button */
      button[kind="formSubmit"] {
        background-color: #dc3545 !important;
        color: white !important;
        font-weight: 500;
        margin-top: 1.5rem;
      }
      button[kind="formSubmit"]:hover {
        background-color: #c82333 !important;
      }
      
      /* Better spacing for sections */
      h3 {
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        font-size: 1.2rem;
        font-weight: 600;
      }
      
      /* Clean input spacing */
      .stNumberInput, .stSelectbox, .stSlider {
        margin-bottom: 1rem;
      }
      
      /* Result spacing */
      .stSuccess, .stError {
        margin-top: 1.5rem;
        padding: 1rem;
        border-radius: 0.5rem;
      }
      
      /* Metric styling */
      [data-testid="stMetricValue"] {
        font-size: 2rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize threshold with optimal value
threshold = optimal_threshold

# Input Form - Minimal Design
if model is not None and scaler is not None:
    with st.form(key="prediction_form"):
        
        # Two column layout for better organization
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Personal Information")
            person_age = st.slider("Age", 18, 100, 25, help="Applicant age in years")
            person_income = st.number_input("Annual Income ($)", min_value=0, value=50000, step=1000, help="Annual gross income")
            person_emp_length = st.slider("Employment (Years)", 0.0, 40.0, 5.0, help="Years at current employment")
            person_home_ownership = st.selectbox("Home Ownership", ['RENT', 'MORTGAGE', 'OWN', 'OTHER'], help="Housing status")

        with col2:
            st.markdown("### Loan Information")
            loan_amnt = st.number_input("Loan Amount ($)", min_value=0, value=10000, step=500, help="Requested loan amount")
            loan_int_rate = st.slider("Interest Rate (%)", 5.0, 25.0, 10.0, format="%.2f", help="Annual percentage rate")
            loan_intent = st.selectbox("Loan Intent", ['PERSONAL', 'EDUCATION', 'MEDICAL', 'VENTURE', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION'], help="Purpose of the loan")
            loan_grade = st.selectbox("Loan Grade", ['A', 'B', 'C', 'D', 'E', 'F', 'G'], help="Lender-assigned credit grade (A = best)")

        # Credit History section - full width for better visibility
        st.markdown("### Credit History")
        col3, col4 = st.columns(2)
        with col3:
            cb_person_cred_hist_length = st.slider("Credit History (Years)", 0, 30, 5, help="Length of credit history in years")
        with col4:
            cb_person_default_on_file = st.selectbox(
                "Previous Default on Record", 
                ['N', 'Y'], 
                help="Has the applicant defaulted on a loan before (missed payments or failed to repay)? This is recorded in the credit bureau."
            )
        
        # Advanced threshold control (collapsed by default)
        with st.expander("Advanced: Adjust Decision Threshold", expanded=False):
            threshold = st.slider(
                "Decision threshold (High risk if P(High) ≥ t)",
                0.05, 0.95, float(optimal_threshold), 0.01,
                help=f"Auto-loaded optimal threshold: {optimal_threshold:.3f}. Lower = more HIGH risk predictions.",
                key="threshold_slider"
            )
            st.caption(f"Default threshold = {optimal_threshold:.3f} (auto-loaded from training). Adjust only if needed.")
        
        # Centered red predict button
        st.markdown("<br>", unsafe_allow_html=True)
        col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
        with col_btn2:
            submit_button = st.form_submit_button(label="Predict Risk", use_container_width=True)
    
    # Prediction Logic
    predict_clicked = submit_button

if predict_clicked:
    if model is None or scaler is None:
        st.error("Model or scaler not loaded. Please ensure both .joblib files are present.")
    else:
        # Columns definitions
        numerical_cols = [
            "person_age",
            "person_income",
            "person_emp_length",
            "loan_amnt",
            "loan_int_rate",
            "loan_percent_income",
            "cb_person_cred_hist_length",
        ]

        final_model_columns = [
            "person_age",
            "person_income",
            "person_emp_length",
            "loan_amnt",
            "loan_int_rate",
            "loan_percent_income",
            "cb_person_cred_hist_length",
            "person_home_ownership_OTHER",
            "person_home_ownership_OWN",
            "person_home_ownership_RENT",
            "loan_intent_EDUCATION",
            "loan_intent_HOMEIMPROVEMENT",
            "loan_intent_MEDICAL",
            "loan_intent_PERSONAL",
            "loan_intent_VENTURE",
            "loan_grade_B",
            "loan_grade_C",
            "loan_grade_D",
            "loan_grade_E",
            "loan_grade_F",
            "loan_grade_G",
            "cb_person_default_on_file_Y",
        ]

        # Initialize processed df with zeros
        processed_df = pd.DataFrame([[0] * len(final_model_columns)], columns=final_model_columns)

        # Populate numerical fields
        processed_df.loc[0, "person_age"] = person_age
        processed_df.loc[0, "person_income"] = person_income
        processed_df.loc[0, "person_emp_length"] = person_emp_length
        processed_df.loc[0, "loan_amnt"] = loan_amnt
        processed_df.loc[0, "loan_int_rate"] = loan_int_rate
        processed_df.loc[0, "cb_person_cred_hist_length"] = cb_person_cred_hist_length

        # Derived feature
        if person_income and person_income > 0:
            processed_df.loc[0, "loan_percent_income"] = loan_amnt / person_income
        else:
            processed_df.loc[0, "loan_percent_income"] = 0.0

        # One-hot encode categoricals (drop_first=True behavior)
        # person_home_ownership baseline dropped: MORTGAGE
        if person_home_ownership == "OTHER":
            processed_df.loc[0, "person_home_ownership_OTHER"] = 1
        elif person_home_ownership == "OWN":
            processed_df.loc[0, "person_home_ownership_OWN"] = 1
        elif person_home_ownership == "RENT":
            processed_df.loc[0, "person_home_ownership_RENT"] = 1
        # else MORTGAGE -> all zeros for this group

        # loan_intent baseline dropped: DEBTCONSOLIDATION
        if loan_intent == "EDUCATION":
            processed_df.loc[0, "loan_intent_EDUCATION"] = 1
        elif loan_intent == "HOMEIMPROVEMENT":
            processed_df.loc[0, "loan_intent_HOMEIMPROVEMENT"] = 1
        elif loan_intent == "MEDICAL":
            processed_df.loc[0, "loan_intent_MEDICAL"] = 1
        elif loan_intent == "PERSONAL":
            processed_df.loc[0, "loan_intent_PERSONAL"] = 1
        elif loan_intent == "VENTURE":
            processed_df.loc[0, "loan_intent_VENTURE"] = 1
        # else DEBTCONSOLIDATION -> all zeros for this group

        # loan_grade baseline dropped: A
        if loan_grade == "B":
            processed_df.loc[0, "loan_grade_B"] = 1
        elif loan_grade == "C":
            processed_df.loc[0, "loan_grade_C"] = 1
        elif loan_grade == "D":
            processed_df.loc[0, "loan_grade_D"] = 1
        elif loan_grade == "E":
            processed_df.loc[0, "loan_grade_E"] = 1
        elif loan_grade == "F":
            processed_df.loc[0, "loan_grade_F"] = 1
        elif loan_grade == "G":
            processed_df.loc[0, "loan_grade_G"] = 1
        # else A -> all zeros for this group

        # cb_person_default_on_file baseline dropped: N
        if cb_person_default_on_file == "Y":
            processed_df.loc[0, "cb_person_default_on_file_Y"] = 1

        # Scale numerical columns with provided scaler
        try:
            processed_df.loc[:, numerical_cols] = scaler.transform(processed_df[numerical_cols])
        except Exception as exc:
            st.error(f"Failed to scale inputs: {exc}")
        else:
            # Predict
            try:
                prediction = int(model.predict(processed_df)[0])
                proba_text = None
                proba1 = None
                if hasattr(model, "predict_proba"):
                    try:
                        proba = model.predict_proba(processed_df)[0]
                        # Assuming class order [0,1]
                        proba0, proba1 = float(proba[0]), float(proba[1])
                        proba_text = f"P(Low)= {proba0:.3f} | P(High)= {proba1:.3f} | t={threshold:.2f}"
                    except Exception:
                        proba_text = None
                        proba1 = None
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
            else:
                # If probability available, use threshold to decide; else use model class
                if proba1 is not None:
                    final_class = 1 if proba1 >= threshold else 0
                else:
                    final_class = prediction

                # Display result with metric
                if final_class == 1:
                    st.error(f"**Prediction: HIGH RISK** (Likely to Default)")
                else:
                    st.success(f"**Prediction: LOW RISK** (Likely to Pay)")
                
                # Show probability metric
                if proba1 is not None:
                    st.metric(label="Default Probability", value=f"{proba1*100:.2f}%")


