# streamlit_etongue_final_with_cloud.py
# Complete updated Streamlit app that:
# - Loads model `herb_xgb_classifier.joblib` (searches artifacts/ and project root)
# - Loads dataset `e_tongue_high_sep_dataset.csv` (searches artifacts/ and project root)
# - Provides Cloud Mode (batch or single sample from dataset), Manual Entry, and Arduino Serial
# - Keeps voice alerts (pyttsx3 local TTS preferred, gTTS fallback)
# - Robust to missing artifacts and provides helpful messages / upload options

import os, json, time, tempfile, textwrap, random
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Optional TTS (online)
try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except Exception:
    GTTS_AVAILABLE = False

# Optional local TTS
try:
    import pyttsx3
    PYTTS3_AVAILABLE = True
except Exception:
    PYTTS3_AVAILABLE = False

# Optional PDF
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

st.set_page_config(page_title="RasaSense — E-Tongue (Cloud Mode)", layout="wide", page_icon="🌿")

# ---------- CONFIG ----------
ARTIFACTS_DIR = "artifacts"
POSSIBLE_MODEL_PATHS = [
    os.path.join(ARTIFACTS_DIR, "herb_xgb_classifier.joblib"),
    os.path.join(ARTIFACTS_DIR, "herb_classifier.joblib"),
    "herb_xgb_classifier.joblib",
    "herb_classifier.joblib",
]
POSSIBLE_DATASET_PATHS = [
    os.path.join(ARTIFACTS_DIR, "e_tongue_high_sep_dataset.csv"),
    "e_tongue_high_sep_dataset.csv",
]
FEATURES_FILE = os.path.join(ARTIFACTS_DIR, "feature_names.joblib")
MEANS_FILE = os.path.join(ARTIFACTS_DIR, "feature_means.joblib")
ENCODER_FILE = os.path.join(ARTIFACTS_DIR, "label_encoder.joblib")
SCALER_FILE = os.path.join(ARTIFACTS_DIR, "scaler.joblib")
PCA_FILE = os.path.join(ARTIFACTS_DIR, "pca.joblib")
KB_FILE = os.path.join(ARTIFACTS_DIR, "knowledgebase_enhanced.csv")
RESULTS_CSV = "results.csv"

DEFAULT_FEATURES = [
    "pH", "Color_R", "Color_G", "Color_B",
    "TDS_ppm", "Temperature_C", "Humidity_pct", "Gas_VOC_ppb"
]

# ---------- LOAD ARTIFACTS & DATA ----------
@st.cache_resource
def load_artifacts_and_model():
    art = {
        "model": None,
        "model_path": None,
        "model_error": None,
        "scaler": None,
        "pca": None,
        "label_encoder": None,
        "feature_names": None,
        "feature_means": None,
    }

    # Try model paths in order
    for p in POSSIBLE_MODEL_PATHS:
        if os.path.exists(p):
            try:
                art["model"] = joblib.load(p)
                art["model_path"] = p
                art["model_error"] = None
                break
            except Exception as e:
                art["model"] = None
                art["model_error"] = f"Failed loading model at {p}: {repr(e)}"
                art["model_path"] = p
                break

    # optional preprocessing artifacts
    if os.path.exists(SCALER_FILE):
        try:
            art["scaler"] = joblib.load(SCALER_FILE)
        except Exception:
            art["scaler"] = None

    if os.path.exists(PCA_FILE):
        try:
            art["pca"] = joblib.load(PCA_FILE)
        except Exception:
            art["pca"] = None

    if os.path.exists(ENCODER_FILE):
        try:
            art["label_encoder"] = joblib.load(ENCODER_FILE)
        except Exception:
            art["label_encoder"] = None

    if os.path.exists(FEATURES_FILE):
        try:
            art["feature_names"] = joblib.load(FEATURES_FILE)
        except Exception:
            art["feature_names"] = None

    if os.path.exists(MEANS_FILE):
        try:
            art["feature_means"] = joblib.load(MEANS_FILE)
        except Exception:
            art["feature_means"] = None

    return art

@st.cache_data
def load_dataset():
    for p in POSSIBLE_DATASET_PATHS:
        if os.path.exists(p):
            try:
                df = pd.read_csv(p)
                return df, p
            except Exception:
                continue
    return pd.DataFrame(), None

@st.cache_data
def load_kb():
    if os.path.exists(KB_FILE):
        try:
            df = pd.read_csv(KB_FILE)
            if "Herb_Name" in df.columns:
                df = df.set_index("Herb_Name")
            return df
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

artifacts = load_artifacts_and_model()
dataset_df, dataset_path = load_dataset()
kb_df = load_kb()

# ---------- SESSION STATE ----------
if "MODEL_AVAILABLE" not in st.session_state:
    st.session_state.MODEL_AVAILABLE = artifacts["model"] is not None and artifacts["model_error"] is None
if "MODEL_PATH" not in st.session_state:
    st.session_state.MODEL_PATH = artifacts.get("model_path")
if "MODEL_LOAD_ERROR" not in st.session_state:
    st.session_state.MODEL_LOAD_ERROR = artifacts.get("model_error")
if "logs" not in st.session_state:
    st.session_state.logs = []
if "expected_features" not in st.session_state:
    # try infer from artifacts.feature_names, else dataset, else default
    fn = artifacts.get("feature_names")
    if fn and isinstance(fn, (list, tuple)):
        st.session_state.expected_features = len(fn)
    elif not dataset_df.empty:
        # assume last column is target
        st.session_state.expected_features = max(1, dataset_df.shape[1] - 1)
    else:
        st.session_state.expected_features = len(DEFAULT_FEATURES)
# Arduino logging flag
if "arduino_logging" not in st.session_state:
    st.session_state.arduino_logging = False

# ---------- TTS Utilities ----------
def _gtts_bytes(text, lang="en"):
    if not GTTS_AVAILABLE:
        return None
    try:
        tts = gTTS(text=text, lang=lang)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tmp.close()
        tts.save(tmp.name)
        with open(tmp.name, "rb") as f:
            data = f.read()
        try:
            os.remove(tmp.name)
        except Exception:
            pass
        return data
    except Exception:
        return None

def _pyttsx3_save_bytes(text):
    if not PYTTS3_AVAILABLE:
        return None
    try:
        engine = pyttsx3.init()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp.close()
        engine.save_to_file(text, tmp.name)
        engine.runAndWait()
        with open(tmp.name, "rb") as f:
            data = f.read()
        try:
            os.remove(tmp.name)
        except Exception:
            pass
        return data
    except Exception:
        return None

def speak_text(text):
    """
    Try local pyttsx3 -> returns bytes if it produced output (for st.audio),
    otherwise try gTTS -> return bytes, otherwise None.
    """
    # Prefer pyttsx3 (offline)
    b = _pyttsx3_save_bytes(text)
    if b:
        return b
    # fallback to gTTS (online)
    b = _gtts_bytes(text)
    if b:
        return b
    return None

# ---------- Prediction Utilities ----------
class DummyModel:
    def __init__(self, classes=None):
        self.classes_ = classes or ["Herb_A", "Herb_B", "Herb_C"]

    def predict(self, X):
        n = len(X)
        return [random.choice(self.classes_) for _ in range(n)]

    def predict_proba(self, X):
        n = len(X)
        k = max(1, len(self.classes_))
        probs = np.ones((n, k)) / k
        return probs

def _infer_feature_names():
    """
    Prefer artifact feature_names. Otherwise choose numeric columns from dataset.
    This avoids string columns like Sample_ID causing conversion errors.
    """
    fn = artifacts.get("feature_names")
    if fn and isinstance(fn, (list, tuple)):
        return list(fn)

    # If dataset present, choose numeric columns likely to be sensors
    if not dataset_df.empty:
        # prefer columns from DEFAULT_FEATURES if they exist in dataset
        present_defaults = [c for c in DEFAULT_FEATURES if c in dataset_df.columns]
        if present_defaults:
            return present_defaults
        # fallback: take numeric dtype columns
        numeric_cols = dataset_df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            # if dataset contains a label column at end that's numeric, user should supply artifact feature_names
            return numeric_cols
        # else fallback to dataset columns except obvious ID/label names
        candidates = [c for c in dataset_df.columns if c.lower() not in ("sample_id", "id", "herb_name", "label", "target")]
        if candidates:
            # try to pick first expected_features columns
            return candidates[:st.session_state.expected_features]
    # final fallback
    return DEFAULT_FEATURES

def _infer_label_classes():
    enc = artifacts.get("label_encoder")
    if enc is not None and hasattr(enc, "classes_"):
        try:
            return [str(x) for x in enc.classes_]
        except Exception:
            pass
    if not dataset_df.empty and dataset_df.shape[1] >= 2:
        try:
            vals = dataset_df.iloc[:, -1].astype(str).unique().tolist()
            return vals
        except Exception:
            pass
    return ["Herb_A", "Herb_B", "Herb_C"]

# if model failed to load, create fallback DummyModel
_model = artifacts.get("model")
if _model is None:
    dummy = DummyModel(classes=_infer_label_classes())
    _model = dummy

def predict_from_sample(sample_dict, feature_names=None):
    """
    Returns (pred_label:str, confidence_pct:float, proba:array|None)
    """
    if feature_names is None:
        feature_names = _infer_feature_names()

    # Build row in right order for model
    row = {col: sample_dict.get(col, np.nan) for col in feature_names}
    df_row = pd.DataFrame([row])

    # Fill means if available
    fm = artifacts.get("feature_means")
    if fm is not None:
        try:
            df_row = df_row.fillna(fm)
        except Exception:
            pass
    else:
        df_row = df_row.fillna(0.0)

    # scaler/pca if available
    Xs = None
    scaler = artifacts.get("scaler")
    pca = artifacts.get("pca")
    try:
        if scaler is not None:
            Xs = scaler.transform(df_row)
        else:
            Xs = df_row.values.astype(float)
    except Exception:
        # attempt coercion column by column
        try:
            Xs = df_row.astype(float).values
        except Exception:
            Xs = df_row.values.astype(float)

    try:
        if pca is not None:
            Xs = pca.transform(Xs)
    except Exception:
        pass

    proba = None
    try:
        if hasattr(_model, "predict_proba"):
            try:
                proba_arr = _model.predict_proba(Xs)
            except Exception:
                proba_arr = _model.predict_proba(df_row)
            proba = proba_arr[0]
        # predict label
        try:
            pred_raw = _model.predict(Xs)
        except Exception:
            pred_raw = _model.predict(df_row)
    except Exception as e:
        # last fallback: try model.predict on raw values
        try:
            pred_raw = _model.predict(df_row.values)
        except Exception:
            raise RuntimeError(f"Model prediction failed: {e}")

    pred_val = pred_raw[0] if isinstance(pred_raw, (list, np.ndarray)) else pred_raw

    # decode label if encoder available
    label = str(pred_val)
    enc = artifacts.get("label_encoder")
    if enc is not None and hasattr(enc, "inverse_transform"):
        try:
            # if pred_val numeric code
            label = enc.inverse_transform([pred_val])[0]
        except Exception:
            try:
                # if pred_val is index
                label = enc.inverse_transform([int(pred_val)])[0]
            except Exception:
                label = str(pred_val)

    # if model returned index and we have dataset classes
    if label == str(pred_val):
        classes = _infer_label_classes()
        try:
            if isinstance(pred_val, (np.integer, int)) and 0 <= int(pred_val) < len(classes):
                label = classes[int(pred_val)]
        except Exception:
            pass

    confidence_pct = 100.0
    if proba is not None:
        try:
            confidence_pct = float(np.max(proba) * 100.0)
        except Exception:
            confidence_pct = 100.0

    return label, round(confidence_pct, 2), proba

# ---------- Result/Report Utilities ----------
def save_result(sample, pred_label, confidence):
    rec = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **{k: sample.get(k, "") for k in sample},
        "Prediction": pred_label,
        "Confidence_pct": confidence
    }
    df = pd.DataFrame([rec])
    if os.path.exists(RESULTS_CSV):
        df.to_csv(RESULTS_CSV, mode="a", header=False, index=False)
    else:
        df.to_csv(RESULTS_CSV, index=False)

def generate_pdf(sample, pred_label, confidence):
    if not REPORTLAB_AVAILABLE:
        # fallback to simple text file
        filename = f"RasaSense_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(filename, "w", encoding="utf-8") as f:
            f.write("RasaSense — E-Tongue Report\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Predicted: {pred_label} (Confidence: {confidence}%)\n\n")
            f.write("Sensor values:\n")
            for k, v in sample.items():
                f.write(f" - {k}: {v}\n")
        return filename
    filename = f"RasaSense_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    c = canvas.Canvas(filename, pagesize=letter)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(160, 750, "RasaSense — E-Tongue Report")
    c.setFont("Helvetica", 10)
    y = 720
    c.drawString(40, y, f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    y -= 18
    c.drawString(40, y, f"Predicted: {pred_label} (Confidence: {confidence}%)")
    y -= 18
    c.drawString(40, y, "Sensor values:")
    y -= 14
    for k, v in sample.items():
        c.drawString(60, y, f"{k}: {v}")
        y -= 14
        if y < 80:
            c.showPage(); y = 740
    c.save()
    return filename

# ---------- UI ----------
st.title("🌿 RasaSense — E-Tongue (Cloud Mode)")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Menu", ["Home", "Instructions", "Classifier", "Dataset", "Knowledgebase", "Logs"])

if page == "Home":
    st.header("RasaSense — portable AI e-tongue (Cloud Mode)")
    st.write("This app looks for model and dataset in the `artifacts/` folder or project root.")
    if st.session_state.MODEL_AVAILABLE:
        st.success(f"Model loaded from: {st.session_state.MODEL_PATH or 'unknown'}")
    else:
        st.warning("Model not loaded. To use your trained model put `herb_xgb_classifier.joblib` in the artifacts/ folder (or upload below).")
        if st.session_state.MODEL_LOAD_ERROR:
            st.code(str(st.session_state.MODEL_LOAD_ERROR)[:1000])

    col1, col2 = st.columns(2)
    with col1:
        st.write("Model path checked:")
        st.write(artifacts.get("model_path"))
    with col2:
        st.write("Dataset path checked:")
        st.write(dataset_path or "not found")

    st.markdown("---")
    st.markdown("Quick actions:")
    if st.button("Upload model (.joblib) to artifacts/"):
        uploaded = st.file_uploader("Select model file (.joblib)", type=["joblib"], key="upload_model")
        if uploaded:
            try:
                save_path = os.path.join(ARTIFACTS_DIR, uploaded.name)
                os.makedirs(ARTIFACTS_DIR, exist_ok=True)
                with open(save_path, "wb") as f:
                    f.write(uploaded.getbuffer())
                st.success(f"Saved model to {save_path}. Refresh app to load it.")
            except Exception as e:
                st.error(f"Failed to save model: {e}")

elif page == "Instructions":
    st.header("Hardware JSON format (Arduino / MCU)")
    st.code('''{"pH":6.8,"Color_R":120,"Color_G":85,"Color_B":140,"TDS_ppm":240,"Temperature_C":26.4,"Humidity_pct":55.2,"Gas_VOC_ppb":120,"Adulteration_Status":"Pure"}''')
    st.markdown("Cloud Mode uses `e_tongue_high_sep_dataset.csv` (place in artifacts/ or project root).")

elif page == "Classifier":
    st.header("Herb Classifier")

    if not st.session_state.MODEL_AVAILABLE:
        st.warning("⚠ Using fallback demo model — place real model + deps for real predictions.")

    mode = st.selectbox("Mode", ["Cloud Mode", "Manual Entry", "Arduino Serial"])
    run = False

    # ---------------- Cloud Mode ----------------
    if mode == "Cloud Mode":
        st.subheader("Cloud Mode — use dataset for predictions (simulates cloud inference)")
        if dataset_df.empty:
            st.warning("Dataset not found. Please place `e_tongue_high_sep_dataset.csv` in artifacts/ or project root, or upload below.")
            uploaded = st.file_uploader("Upload dataset CSV (optional)", type=["csv"], key="upload_dataset_cloud")
            if uploaded:
                try:
                    df_uploaded = pd.read_csv(uploaded)
                    dataset_df = df_uploaded
                    st.success("Dataset uploaded and loaded into session (temporary).")
                except Exception as e:
                    st.error(f"Failed reading uploaded dataset: {e}")
        else:
            st.write(f"Dataset loaded ({dataset_df.shape[0]} rows, {dataset_df.shape[1]} columns).")
        if not dataset_df.empty:
            col_run1, col_run2 = st.columns([1, 1])
            with col_run1:
                if st.button("Run Cloud: Predict single random sample"):
                    # pick numeric feature names and build sample
                    feature_names = _infer_feature_names()
                    row = dataset_df.sample(1).iloc[0]
                    sample = {}
                    for f in feature_names:
                        # if dataset has non-numeric, try to coerce, else default 0.0
                        try:
                            sample[f] = float(row.get(f, 0.0)) if pd.notna(row.get(f, None)) else 0.0
                        except Exception:
                            sample[f] = 0.0
                    # preserve Adulteration_Status if present in dataset
                    if "Adulteration_Status" in dataset_df.columns:
                        sample["Adulteration_Status"] = row.get("Adulteration_Status", "Pure")
                    run = "single"
            with col_run2:
                if st.button("Run Cloud: Predict entire dataset (batch)"):
                    run = "batch"

    # ---------------- Manual Entry ----------------
    elif mode == "Manual Entry":
        st.subheader("Manual Entry — paste measured values")
        feature_names = _infer_feature_names()
        cols = st.columns(2)
        manual_sample = {}
        for i, fname in enumerate(feature_names):
            with cols[i % 2]:
                manual_sample[fname] = st.number_input(fname, value=float(artifacts.get("feature_means", {}).get(fname, 0.0)))
        Adulteration_Status = st.selectbox("Adulteration Status (for logging)", ["Pure", "Adulterated"])
        manual_sample["Adulteration_Status"] = Adulteration_Status
        if st.button("Run Manual Prediction"):
            sample = manual_sample
            run = "single"

    # ---------------- Arduino Serial ----------------
    else:
        st.subheader("Arduino Serial (one JSON line expected / continuous logging)")

        port = st.text_input("Serial port (COM3 or /dev/ttyUSB0)", value="COM3")
        baud = st.number_input("Baud rate", value=9600)

        col_a, col_b, col_c = st.columns([1,1,1])
        read_one = col_a.button("Read one sample from Serial")
        start_logging = col_b.button("Start Logging from Arduino")
        stop_logging = col_c.button("Stop Logging")

        # single read behavior
        if read_one:
            try:
                import serial
                ser = serial.Serial(port, baud, timeout=3)
                raw = ser.readline().decode("utf-8").strip()
                ser.close()
                # try JSON parse
                try:
                    data_parsed = json.loads(raw)
                except Exception:
                    # try numeric CSV aligned to feature names
                    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
                    nums = [float(x) for x in parts]
                    feature_names = _infer_feature_names()
                    data_parsed = {feature_names[i]: nums[i] for i in range(min(len(nums), len(feature_names)))}
                # ensure Adulteration_Status exists
                if "Adulteration_Status" not in data_parsed:
                    data_parsed["Adulteration_Status"] = "Pure"
                sample = data_parsed
                run = "single"
                st.write("Raw serial:", raw)
            except ModuleNotFoundError:
                st.error("pyserial not installed. Install via `pip install pyserial` to use Arduino mode.")
            except Exception as e:
                st.error(f"Serial read failed: {e}")

        # logging controls
        if start_logging:
            st.session_state.arduino_logging = True
            st.success("Started Arduino logging...")

        if stop_logging:
            st.session_state.arduino_logging = False
            st.warning("Stopped Arduino logging.")

        # continuous logging loop (blocks the session while running)
        if st.session_state.arduino_logging:
            placeholder = st.empty()
            try:
                import serial
                ser = serial.Serial(port, baud, timeout=2)
                while st.session_state.arduino_logging:
                    raw = ser.readline().decode("utf-8").strip()
                    if not raw:
                        time.sleep(0.1)
                        continue
                    # parse:
                    try:
                        data_parsed = json.loads(raw)
                    except Exception:
                        parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
                        try:
                            nums = [float(x) for x in parts]
                            feature_names = _infer_feature_names()
                            data_parsed = {feature_names[i]: nums[i] for i in range(min(len(nums), len(feature_names)))}
                        except Exception:
                            data_parsed = {}
                    if "Adulteration_Status" not in data_parsed:
                        data_parsed["Adulteration_Status"] = "Pure"

                    # prepare sample for model using inferred feature names
                    feature_names = _infer_feature_names()
                    sample_for_model = {}
                    for f in feature_names:
                        try:
                            sample_for_model[f] = float(data_parsed.get(f, data_parsed.get(f.replace(" ", "_"), np.nan)))
                        except Exception:
                            sample_for_model[f] = 0.0
                    # keep adulteration status
                    sample_for_model["Adulteration_Status"] = data_parsed.get("Adulteration_Status", "Pure")

                    # predict
                    try:
                        pred_label, confidence, proba = predict_from_sample(sample_for_model, feature_names=feature_names)
                    except Exception as exc:
                        placeholder.error(f"Prediction error: {exc}")
                        st.session_state.arduino_logging = False
                        break

                    # save & display
                    save_result(sample_for_model, pred_label, confidence)
                    with placeholder.container():
                        st.markdown("### Arduino Live Sample")
                        st.write("Raw:", raw)
                        st.success(f"Predicted: {pred_label} (Confidence: {confidence}%)")
                        st.json(sample_for_model)

                    # voice alerts
                    is_adulterated = str(sample_for_model.get("Adulteration_Status", "Pure")).lower() == "adulterated"
                    if is_adulterated:
                        voice_text = f"Alert. The sample is adulterated. Predicted herb {pred_label}. Do not use."
                    else:
                        voice_text = f"Identified {pred_label}. Confidence {confidence} percent."
                    audio = speak_text(voice_text)
                    if audio:
                        st.audio(audio, format="audio/mp3")

                    # small delay
                    for _ in range(10):
                        time.sleep(0.05)
                        if not st.session_state.arduino_logging:
                            break

                try:
                    ser.close()
                except Exception:
                    pass

            except ModuleNotFoundError:
                st.error("pyserial not installed. Install via `pip install pyserial` to use Arduino mode.")
                st.session_state.arduino_logging = False
            except Exception as e:
                st.error(f"Serial error: {e}")
                st.session_state.arduino_logging = False

    # ---------------- RUN PREDICTION ----------------
    if run:
        # Batch processing
        if run == "batch":
            st.info("Running batch predictions on dataset...")
            results = []
            feature_names = _infer_feature_names()
            for _, row in dataset_df.iterrows():
                # build sample dict mapping feature_names -> row values (if dataset includes target column, row may include it)
                sample_row = {}
                for f in feature_names:
                    try:
                        sample_row[f] = float(row.get(f, 0.0)) if pd.notna(row.get(f, None)) else 0.0
                    except Exception:
                        sample_row[f] = 0.0
                # if dataset has target column named differently, ignore
                try:
                    pred_label, confidence, _ = predict_from_sample(sample_row, feature_names=feature_names)
                except Exception as e:
                    pred_label, confidence = "ERROR", 0.0
                results.append({**sample_row, "Prediction": pred_label, "Confidence_pct": confidence, "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
            df_out = pd.DataFrame(results)
            st.success("Batch prediction complete.")
            st.dataframe(df_out.head(200))
            # allow download
            csv_bytes = df_out.to_csv(index=False).encode("utf-8")
            st.download_button("Download batch results CSV", csv_bytes, file_name=f"cloud_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            # optionally save to RESULTS_CSV
            try:
                if os.path.exists(RESULTS_CSV):
                    df_out.to_csv(RESULTS_CSV, mode="a", header=False, index=False)
                else:
                    df_out.to_csv(RESULTS_CSV, index=False)
                st.info(f"Saved results to {RESULTS_CSV}")
            except Exception:
                pass

        # Single sample processing
        else:
            # 'sample' variable prepared earlier
            feature_names = _infer_feature_names()
            # if sample contains more keys (e.g., dataset row included target), ensure model features are used
            # ensure numeric coercion
            sample_for_model = {}
            for f in feature_names:
                try:
                    sample_for_model[f] = float(sample.get(f, sample.get(f.replace(" ", "_"), np.nan)))
                except Exception:
                    sample_for_model[f] = 0.0
            # preserve Adulteration_Status if provided
            if "Adulteration_Status" not in sample_for_model:
                sample_for_model["Adulteration_Status"] = sample.get("Adulteration_Status", "Pure")

            with st.spinner("Analyzing sample..."):
                prog = st.progress(0)
                for i in range(6):
                    time.sleep(0.08)
                    prog.progress(int((i + 1) * (100/6)))

            try:
                pred_label, confidence, proba = predict_from_sample(sample_for_model, feature_names=feature_names)
            except Exception as exc:
                st.error(f"Prediction error: {exc}")
                st.stop()

            is_adulterated = str(sample_for_model.get("Adulteration_Status", "Pure")).lower() == "adulterated"

            if is_adulterated:
                try:
                    with st.modal("Adulterated Sample"):
                        st.error(f"⚠ Sample ADULTERATED — Predicted: {pred_label} (Confidence: {confidence}%)")
                        st.json(sample_for_model)
                        st.button("Acknowledge")
                except Exception:
                    st.error(f"ADULTERATED — Predicted: {pred_label} (Confidence: {confidence}%)")
                    st.json(sample_for_model)

                voice_text = f"Alert. The sample is adulterated. Predicted herb {pred_label}. Do not use."
                audio = speak_text(voice_text)
                if audio:
                    st.audio(audio, format="audio/mp3")
                else:
                    st.warning("Voice not available (install pyttsx3/gTTS).")
                st.error(f"ADULTERATED — {pred_label} (Confidence: {confidence}%)")

            else:
                kb_entry = kb_df.loc[pred_label].to_dict() if (not kb_df.empty and pred_label in kb_df.index) else None
                try:
                    with st.modal(f"Pure — {pred_label}"):
                        st.success(f"✅ PURE — Predicted: {pred_label} (Confidence: {confidence}%)")
                        st.json(sample_for_model)
                        st.markdown("### Medicinal Properties & Benefits")
                        if kb_entry:
                            st.write(kb_entry.get("Medicinal_Properties_and_Benefits",""))
                            st.markdown("### Ayurvedic Historical Context")
                            st.write(kb_entry.get("Ayurvedic_Historical_Context",""))
                            st.markdown("### Botanical Identification")
                            st.write(kb_entry.get("Botanical_Identification",""))
                            st.markdown("### Recommended Preparations")
                            st.write(kb_entry.get("Recommended_Preparations",""))
                        else:
                            st.info("KB entry not found for this herb.")
                        st.button("Close")
                except Exception:
                    st.success(f"PURE — {pred_label} (Confidence: {confidence}%)")
                    st.json(sample_for_model)

                if kb_entry:
                    short = kb_entry.get("Medicinal_Properties_and_Benefits","")
                    voice_text = f"Identified {pred_label}. Sample is pure. Benefits: {str(short).split('.')[0]}"
                else:
                    voice_text = f"Identified {pred_label}. Sample is pure."

                audio = speak_text(voice_text)
                if audio:
                    st.audio(audio, format="audio/mp3")
                else:
                    st.info("Voice not available (install pyttsx3/gTTS).")

                st.success(f"PURE — {pred_label} (Confidence: {confidence}%)")
                if kb_entry:
                    st.markdown("*Medicinal properties (brief):*")
                    st.write(kb_entry.get("Medicinal_Properties_and_Benefits",""))
                    st.markdown("*Ayurvedic context (brief):*")
                    st.write(kb_entry.get("Ayurvedic_Historical_Context",""))

            # pH additional check / voice
            try:
                ph_val = float(sample_for_model.get("pH", 0.0))
                if ph_val < 5.5 or ph_val > 8.5:
                    st.error("⚠️ Abnormal pH detected.")
                    ph_alert = "Warning. Abnormal pH detected."
                    audio2 = speak_text(ph_alert)
                    if audio2:
                        st.audio(audio2, format="audio/mp3")
            except Exception:
                pass

            save_result(sample_for_model, pred_label, confidence)
            pdf = generate_pdf(sample_for_model, pred_label, confidence)
            if pdf:
                try:
                    with open(pdf, "rb") as f:
                        st.download_button("Download Report", f, file_name=os.path.basename(pdf))
                except Exception:
                    st.info(f"Report saved at {pdf} on server.")

elif page == "Dataset":
    st.header("Dataset / Upload")
    if not dataset_df.empty:
        st.write(f"Loaded dataset from: {dataset_path}")
        st.dataframe(dataset_df.head(200))
        st.write("Shape:", dataset_df.shape)
    else:
        st.info("No dataset found in artifacts/ or project root.")
        uploaded = st.file_uploader("Upload dataset CSV (optional)", type=["csv"])
        if uploaded:
            try:
                dfu = pd.read_csv(uploaded)
                st.session_state["uploaded_dataset"] = dfu
                st.success("Uploaded dataset loaded in session (temporary).")
                st.dataframe(dfu.head())
            except Exception as e:
                st.error(f"Failed to read uploaded CSV: {e}")

elif page == "Knowledgebase":
    st.header("Knowledgebase")
    if kb_df.empty:
        st.warning("KB not found at artifacts/knowledgebase_enhanced.csv")
        uploaded_kb = st.file_uploader("Upload knowledgebase CSV (optional)", type=["csv"])
        if uploaded_kb:
            try:
                dfkb = pd.read_csv(uploaded_kb)
                if "Herb_Name" in dfkb.columns:
                    dfkb = dfkb.set_index("Herb_Name")
                st.session_state["kb_temp"] = dfkb
                st.success("KB uploaded to session.")
                st.dataframe(dfkb.head())
            except Exception as e:
                st.error(f"Failed to load KB: {e}")
    else:
        herb = st.selectbox("Choose herb", ["--select--"] + list(kb_df.index))
        if herb and herb != "--select--":
            st.write(kb_df.loc[herb].to_dict())
        st.markdown("---")
        st.dataframe(kb_df.reset_index().head(200))

elif page == "Logs":
    st.header("Logs")
    if os.path.exists(RESULTS_CSV):
        try:
            st.dataframe(pd.read_csv(RESULTS_CSV).sort_values("Timestamp", ascending=False).head(500))
        except Exception:
            st.dataframe(pd.read_csv(RESULTS_CSV).tail(500))
    else:
        st.info("No logs yet. Run classification to generate results.")
