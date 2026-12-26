from pathlib import Path
import pickle
import pandas as pd
import streamlit as st
from tensorflow import keras

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Credit Card Default Prediction", page_icon="💳", layout="wide")
st.title("💳 Credit Card Default Prediction System")
st.caption("Version 2 · 23 inputs")
st.write("Estimate next month's default score from six months of account history.")
st.caption("Classroom demonstration only. Use fictional inputs. This model has not been assessed for lending decisions or fairness.")

@st.cache_resource
def load_bundle(folder):
    path = Path(folder)
    # Only use artifacts exported by your own notebook.
    model = keras.models.load_model(path / "ann_model.keras", compile=False)
    with open(path / "preprocessor.pkl", "rb") as f:
        prep = pickle.load(f)
    with open(path / "feature_names.pkl", "rb") as f:
        names = pickle.load(f)
    encoder = prep.named_transformers_["cat"].named_steps["encoding"]
    categories = dict(zip(encoder.feature_names_in_, encoder.categories_))
    return model, prep, names, categories

if not all((ROOT / f).exists() for f in ("ann_model.keras", "preprocessor.pkl", "feature_names.pkl")):
    st.warning("Run the training notebook through the export step and place the three exported files beside app.py.")
    st.stop()

model, prep, names, categories = load_bundle(str(ROOT))
if list(prep.feature_names_in_) != names or model.input_shape[-1] != len(prep.get_feature_names_out()):
    st.error("The exported files do not match. Use files from the same notebook run.")
    st.stop()


def reset():
    # Restore the initial field values.
    for name in names:
        st.session_state.pop(name, None)


fields = {}

# A container lets each numeric edit update independently of Predict.
with st.container(border=True):
    st.subheader("👤 Customer Information")
    a, b = st.columns(2)
    fields["LIMIT_BAL"] = a.number_input("Credit Limit", min_value=1, value=100000, step=1000, key="LIMIT_BAL")
    fields["AGE"] = b.number_input("Age", min_value=18, max_value=120,
                                    value=35, step=1, key="AGE")
    c, d, e = st.columns(3)
    for col, name, label in [(c, "SEX", "Gender"), (d, "EDUCATION", "Education"),
                             (e, "MARRIAGE", "Marital Status")]:
        fields[name] = col.selectbox(label, categories[name].tolist(), key=name)

    st.divider()
    st.subheader("📊 Six Months of Financial History")
    st.caption("Month 1 is the most recent. Use the dataset’s monetary units and repayment codes.")
    st.caption("The + and − buttons adjust credit by 1,000, bills by 500 and payments by 100. Type any exact whole amount directly.")

    for i, code in enumerate(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"], 1):
        a, b, c = st.columns(3)
        bill, payment = f"BILL_AMT{i}", f"PAY_AMT{i}"
        fields[code] = a.selectbox(f"Month {i} - Repayment Status", list(range(-2, 9)),
                                   index=2, key=code)
        fields[bill] = b.number_input(f"Month {i} - Bill Amount",
                                       value=15000, step=500, key=bill)
        fields[payment] = c.number_input(f"Month {i} - Payment Amount", min_value=0,
                                         value=3000, step=100, key=payment)

    st.divider()
    left, right = st.columns(2)
    submitted = left.button("Predict", type="primary", use_container_width=True)
    right.button("Reset", on_click=reset, use_container_width=True)

if submitted:
    row = pd.DataFrame([fields])[names]
    inputs = prep.transform(row).astype("float32")
    score = float(model(inputs, training=False).numpy()[0, 0])
    st.subheader("🎯 Prediction Result")
    a, b = st.columns(2)
    if score >= 0.5:
        a.error("⚠️ Customer is predicted to default.")
    else:
        a.success("✅ Customer is predicted not to default.")
    b.metric("Default Score", f"{score:.2%}")
    st.progress(score)
    st.caption("Classification threshold is 50%. The model score is an uncalibrated estimate.")

st.divider()
st.caption("Developed by Peddireddy Murali Krishna Reddy | Artificial Neural Network | Innomatics Research Labs")
