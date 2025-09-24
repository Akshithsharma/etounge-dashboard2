
# Streamlit E-Tongue — final consolidated version
# - Instructions on Home page
# - Arduino Mode integrated in Classifier
# - Voice alerts simplified to pure/adulterated only

import os
import json
import time
import tempfile
import random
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

st.set_page_config(page_title="RasaSense — E-Tongue", layout="wide", page_icon="🌿")

# ---------- CONFIG ----------
ARTIFACTS_DIR = "artifacts"
POSSIBLE_MODEL_PATHS = [
    os.path.join(ARTIFACTS_DIR, "herb_xgb_classifier.joblib"),
    os.path.join(ARTIFACTS_DIR, "herb_classifier.joblib"),
    "herb_xgb_classifier.joblib",
    "herb_classifier.joblib",
]
POSSIBLE_DATASET_PATHS = [
    os.path.join(ARTIFACTS_DIR, "e_tongue_dataset_small.csv"),
    os.path.join(ARTIFACTS_DIR, "e_tongue_high_sep_dataset.csv"),
    "e_tongue_dataset_small.csv",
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
    fn = artifacts.get("feature_names")
    if fn and isinstance(fn, (list, tuple)):
        st.session_state.expected_features = len(fn)
    elif not dataset_df.empty:
        st.session_state.expected_features = max(1, dataset_df.shape[1] - 1)
    else:
        st.session_state.expected_features = len(DEFAULT_FEATURES)
# Arduino logging flag
if "arduino_logging" not in st.session_state:
    st.session_state.arduino_logging = False

# ---------- TTS Utilities (enhanced) ----------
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
        try:
            rate = engine.getProperty('rate')
            engine.setProperty('rate', max(120, rate-40))
        except Exception:
            pass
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

def speak_text(text, prefer='pyttsx3', repeats=1):
    """
    Try engines in preferred order and optionally repeat the phrase for emphasis.
    Returns bytes for st.audio (first successful engine output), or None.
    """
    engines = []
    if prefer == 'pyttsx3':
        engines = ['pyttsx3', 'gtts']
    else:
        engines = ['gtts', 'pyttsx3']

    for _ in range(repeats):
        for e in engines:
            if e == 'pyttsx3' and PYTTS3_AVAILABLE:
                b = _pyttsx3_save_bytes(text)
                if b:
                    return b
            if e == 'gtts' and GTTS_AVAILABLE:
                b = _gtts_bytes(text)
                if b:
                    return b
    return None

# ---------- Prediction Utilities ----------
class DummyModel:
    def __init__(self, classes=None):   # <-- fixed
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
    fn = artifacts.get("feature_names")
    if fn and isinstance(fn, (list, tuple)):
        return list(fn)

    if not dataset_df.empty:
        present_defaults = [c for c in DEFAULT_FEATURES if c in dataset_df.columns]
        if present_defaults:
            return present_defaults
        numeric_cols = dataset_df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            return numeric_cols
        candidates = [c for c in dataset_df.columns if c.lower() not in ("sample_id", "id", "herb_name", "label", "target")]
        if candidates:
            return candidates[:st.session_state.expected_features]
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

_model = artifacts.get("model")
if _model is None:
    dummy = DummyModel(classes=_infer_label_classes())
    _model = dummy

def predict_from_sample(sample_dict, feature_names=None):
    if feature_names is None:
        feature_names = _infer_feature_names()

    row = {col: sample_dict.get(col, np.nan) for col in feature_names}
    df_row = pd.DataFrame([row])

    fm = artifacts.get("feature_means")
    if fm is not None:
        try:
            df_row = df_row.fillna(fm)
        except Exception:
            pass
    else:
        df_row = df_row.fillna(0.0)

    Xs = None
    scaler = artifacts.get("scaler")
    pca = artifacts.get("pca")
    try:
        if scaler is not None:
            Xs = scaler.transform(df_row)
        else:
            Xs = df_row.values.astype(float)
    except Exception:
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
        try:
            pred_raw = _model.predict(Xs)
        except Exception:
            pred_raw = _model.predict(df_row)
    except Exception as e:
        try:
            pred_raw = _model.predict(df_row.values)
        except Exception:
            raise RuntimeError(f"Model prediction failed: {e}")

    pred_val = pred_raw[0] if isinstance(pred_raw, (list, np.ndarray)) else pred_raw

    label = str(pred_val)
    enc = artifacts.get("label_encoder")
    if enc is not None and hasattr(enc, "inverse_transform"):
        try:
            label = enc.inverse_transform([pred_val])[0]
        except Exception:
            try:
                label = enc.inverse_transform([int(pred_val)])[0]
            except Exception:
                label = str(pred_val)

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
    # simple text fallback (reportlab optional)
    filename = f"RasaSense_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write("RasaSense — E-Tongue Report\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Predicted: {pred_label} (Confidence: {confidence}%)\n\n")
        f.write("Sensor values:\n")
        for k, v in sample.items():
            f.write(f" - {k}: {v}\n")
    return filename

# ---------- UI ----------
st.title("🌿 RasaSense — E-Tongue")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Menu", ["Home", "Classifier", "Dataset", "Knowledgebase", "Logs"])

# Sidebar voice settings
st.sidebar.markdown("---")
st.sidebar.subheader("Voice / Alert settings")
voice_engine = st.sidebar.selectbox("Preferred TTS engine", ("pyttsx3 (offline)", "gTTS (online)"),
                                    index=0 if PYTTS3_AVAILABLE else 1)
enhanced_voice = st.sidebar.checkbox("Enable enhanced voice alerts (repeats for adulteration)", value=True)
voice_repeats = st.sidebar.slider("Repeat voice alert times (when critical)", 1, 3, 2)
confidence_announcement = st.sidebar.checkbox("Announce confidence in voice", value=True)

# Home page with instructions moved in
if page == "Home":
    st.header("RasaSense — portable AI e-tongue")
    st.write("This app looks for model and dataset in the artifacts/ folder or project root.")
    if st.session_state.MODEL_AVAILABLE:
        st.success(f"Model loaded from: {st.session_state.MODEL_PATH or 'unknown'}")
    else:
        st.warning("Model not loaded. To use your trained model put herb_xgb_classifier.joblib in the artifacts/ folder (or upload below).")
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

    # Instructions on Home
    with st.expander("Instructions & Arduino JSON example", expanded=True):
        st.markdown("*Arduino / MCU JSON format (single-line JSON or CSV)*")
        st.code('{"pH":6.8,"Color_R":120,"Color_G":85,"Color_B":140,"TDS_ppm":240,"Temperature_C":26.4,"Humidity_pct":55.2,"Gas_VOC_ppb":120,"Adulteration_Status":"Pure"}')
        st.markdown(
            "- Send *one JSON object per line* over serial (Serial.println(jsonString)).\n"
            "- Or send comma-separated numeric values in the order shown by the feature list.\n"
            "- For Arduino, include a field Adulteration_Status with values Pure or Adulterated if available."
        )
        st.markdown("*Dataset*: The app will prefer artifacts/e_tongue_dataset_small.csv if present.  \n*Knowledgebase*: The app expects artifacts/knowledgebase_enhanced.csv for herb details.")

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

# Classifier page (includes Arduino Mode)
elif page == "Classifier":
    st.header("Herb Classifier")

    if not st.session_state.MODEL_AVAILABLE:
        st.warning("⚠ Using fallback demo model — place real model + deps for real predictions.")

    mode = st.selectbox("Mode", ["Cloud Mode", "Manual Entry", "Arduino Mode"])
    run = False

    # ---------------- Cloud Mode ----------------
    if mode == "Cloud Mode":
        st.subheader("Cloud Mode — use dataset for predictions (simulates cloud inference)")
        if dataset_df.empty:
            st.warning("Dataset not found. Please place e_tongue_dataset_small.csv in artifacts/ or project root, or upload below.")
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
                    feature_names = _infer_feature_names()
                    row = dataset_df.sample(1).iloc[0]
                    sample = {}
                    for f in feature_names:
                        try:
                            sample[f] = float(row.get(f, 0.0)) if pd.notna(row.get(f, None)) else 0.0
                        except Exception:
                            sample[f] = 0.0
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

    # ---------------- Arduino Mode ----------------
    else:
        st.subheader("Arduino Mode — serial JSON or CSV input")
        st.info("Use the Home page 'Instructions & Arduino JSON example' for suggested JSON format and Arduino tips.")

        port = st.text_input("Serial port (COM3 or /dev/ttyUSB0)", value="COM3")
        baud = st.number_input("Baud rate", value=9600)

        col_a, col_b, col_c = st.columns([1, 1, 1])
        read_one = col_a.button("Read one sample from Serial")
        start_logging = col_b.button("Start Logging from Arduino")
        stop_logging = col_c.button("Stop Logging")

        if read_one:
            try:
                import serial
                ser = serial.Serial(port, baud, timeout=3)
                raw = ser.readline().decode("utf-8").strip()
                ser.close()
                try:
                    data_parsed = json.loads(raw)
                except Exception:
                    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
                    nums = [float(x) for x in parts]
                    feature_names = _infer_feature_names()
                    data_parsed = {feature_names[i]: nums[i] for i in range(min(len(nums), len(feature_names)))}
                if "Adulteration_Status" not in data_parsed:
                    data_parsed["Adulteration_Status"] = "Pure"
                sample = data_parsed
                run = "single"
                st.write("Raw serial:", raw)
            except ModuleNotFoundError:
                st.error("pyserial not installed. Install via pip install pyserial to use Arduino mode.")
            except Exception as e:
                st.error(f"Serial read failed: {e}")

        if start_logging:
            st.session_state.arduino_logging = True
            st.success("Started Arduino logging...")

        if stop_logging:
            st.session_state.arduino_logging = False
            st.warning("Stopped Arduino logging.")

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

                    feature_names = _infer_feature_names()
                    sample_for_model = {}
                    for f in feature_names:
                        try:
                            sample_for_model[f] = float(data_parsed.get(f, data_parsed.get(f.replace(" ", "_"), np.nan)))
                        except Exception:
                            sample_for_model[f] = 0.0
                    sample_for_model["Adulteration_Status"] = data_parsed.get("Adulteration_Status", "Pure")

                    try:
                        pred_label, confidence, proba = predict_from_sample(sample_for_model, feature_names=feature_names)
                    except Exception as exc:
                        placeholder.error(f"Prediction error: {exc}")
                        st.session_state.arduino_logging = False
                        break

                    save_result(sample_for_model, pred_label, confidence)
                    with placeholder.container():
                        st.markdown("### Arduino Live Sample")
                        st.write("Raw:", raw)
                        st.success(f"Predicted: {pred_label} (Confidence: {confidence}%)")
                        st.json(sample_for_model)

                    # simplified voice alerts
                    is_adulterated = str(sample_for_model.get("Adulteration_Status", "Pure")).lower() == "adulterated"

                    if is_adulterated:
                        voice_msg = "Adulterated sample detected. Warning!"
                        repeats = voice_repeats if enhanced_voice else 1
                        audio = speak_text(voice_msg, prefer='pyttsx3' if 'pyttsx3' in voice_engine.lower() else 'gtts', repeats=repeats)
                    else:
                        voice_msg = "Sample is pure."
                        if confidence_announcement:
                            voice_msg += f" Confidence {confidence} percent."
                        audio = speak_text(voice_msg, prefer='pyttsx3' if 'pyttsx3' in voice_engine.lower() else 'gtts', repeats=1)

                    if audio:
                        st.audio(audio, format="audio/mp3")

                    # pH abnormality voice (kept)
                    try:
                        ph_val = float(sample_for_model.get("pH", 0.0))
                        if ph_val < 5.5 or ph_val > 8.5:
                            ph_alert = f"Warning. Abnormal pH detected: {ph_val}."
                            audio2 = speak_text(ph_alert, prefer='pyttsx3' if 'pyttsx3' in voice_engine.lower() else 'gtts', repeats=1)
                            if audio2:
                                st.audio(audio2, format="audio/mp3")
                    except Exception:
                        pass

                    for _ in range(10):
                        time.sleep(0.05)
                        if not st.session_state.arduino_logging:
                            break

                try:
                    ser.close()
                except Exception:
                    pass

            except ModuleNotFoundError:
                st.error("pyserial not installed. Install via pip install pyserial to use Arduino mode.")
                st.session_state.arduino_logging = False
            except Exception as e:
                st.error(f"Serial error: {e}")
                st.session_state.arduino_logging = False

    # ---------------- RUN PREDICTION (shared single / batch) ----------------
    if run:
        if run == "batch":
            st.info("Running batch predictions on dataset...")
            results = []
            feature_names = _infer_feature_names()
            for _, row in dataset_df.iterrows():
                sample_row = {}
                for f in feature_names:
                    try:
                        sample_row[f] = float(row.get(f, 0.0)) if pd.notna(row.get(f, None)) else 0.0
                    except Exception:
                        sample_row[f] = 0.0
                try:
                    pred_label, confidence, _ = predict_from_sample(sample_row, feature_names=feature_names)
                except Exception as e:
                    pred_label, confidence = "ERROR", 0.0
                results.append({**sample_row, "Prediction": pred_label, "Confidence_pct": confidence, "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
            df_out = pd.DataFrame(results)
            st.success("Batch prediction complete.")
            st.dataframe(df_out.head(200))
            csv_bytes = df_out.to_csv(index=False).encode("utf-8")
            st.download_button("Download batch results CSV", csv_bytes, file_name=f"cloud_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            try:
                if os.path.exists(RESULTS_CSV):
                    df_out.to_csv(RESULTS_CSV, mode="a", header=False, index=False)
                else:
                    df_out.to_csv(RESULTS_CSV, index=False)
                st.info(f"Saved results to {RESULTS_CSV}")
            except Exception:
                pass

        else:
            feature_names = _infer_feature_names()
            sample_for_model = {}
            for f in feature_names:
                try:
                    sample_for_model[f] = float(sample.get(f, sample.get(f.replace(" ", "_"), np.nan)))
                except Exception:
                    sample_for_model[f] = 0.0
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

                voice_text = "Adulterated sample detected. Warning!"
                audio = speak_text(voice_text, prefer='pyttsx3' if 'pyttsx3' in voice_engine.lower() else 'gtts', repeats=voice_repeats if enhanced_voice else 1)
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

                voice_text = "Sample is pure."
                if confidence_announcement:
                    voice_text += f" Confidence {confidence} percent."
                audio = speak_text(voice_text, prefer='pyttsx3' if 'pyttsx3' in voice_engine.lower() else 'gtts', repeats=1)
                if audio:
                    st.audio(audio, format="audio/mp3")
                else:
                    st.info("Voice not available (install pyttsx3/gTTS).")

                st.success(f"PURE — {pred_label} (Confidence: {confidence}%)")
                if kb_entry:
                    st.markdown("Medicinal properties (brief):")
                    st.write(kb_entry.get("Medicinal_Properties_and_Benefits",""))
                    st.markdown("Ayurvedic context (brief):")
                    st.write(kb_entry.get("Ayurvedic_Historical_Context",""))

            try:
                ph_val = float(sample_for_model.get("pH", 0.0))
                if ph_val < 5.5 or ph_val > 8.5:
                    st.error("⚠ Abnormal pH detected.")
                    ph_alert = "Warning. Abnormal pH detected."
                    audio2 = speak_text(ph_alert, prefer='pyttsx3' if 'pyttsx3' in voice_engine.lower() else 'gtts', repeats=1)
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

# Dataset page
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
                df_uploaded = pd.read_csv(uploaded)
                st.success("Dataset uploaded for this session.")
                st.dataframe(df_uploaded.head(200))
            except Exception as e:
                st.error(f"Failed reading uploaded dataset: {e}")

# Knowledgebase page
elif page == "Knowledgebase":
    st.header("Knowledgebase")
    if kb_df.empty:
        st.info("Knowledgebase not found. Place artifacts/knowledgebase_enhanced.csv and refresh.")
    else:
        st.write(f"Knowledgebase loaded ({kb_df.shape[0]} entries).")
        st.dataframe(kb_df.reset_index().head(200))

# Logs page
elif page == "Logs":
    st.header("Logs")
    if os.path.exists(RESULTS_CSV):
        try:
            df_logs = pd.read_csv(RESULTS_CSV)
            st.dataframe(df_logs.tail(200))
        except Exception:
            st.info("Results file exists but cannot be read.")
    else:
        st.info("No results saved yet.")

# End of app
