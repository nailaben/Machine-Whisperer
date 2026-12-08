from pathlib import Path
import base64
import json
import os
import sqlite3
import sys
import textwrap
import uuid
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

import streamlit as st

STYLING = Path(__file__).parent / "styling"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sprint4.deployment.final_model import THRESHOLD, predict_anomalies
from sprint4.deployment.failure_cause_model import predict_possible_failure_causes

st.set_page_config(page_title="Machine Whisperer", layout="wide")


# ==============================
# HELPERS
# ==============================

def load_css(filename):
    css = (STYLING / filename).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


ECG_PATH = "M0 30 H58 L66 30 L72 14 L80 46 L88 6 L97 36 L104 30 H146 L154 30 L159 21 L166 30 H248"


def ecg():
    st.markdown(
        f'<div class="ecg"><svg viewBox="0 0 248 56" width="100%" height="56" fill="none">'
        f'<path d="{ECG_PATH}" class="ecg-base"/>'
        f'<path d="{ECG_PATH}" class="ecg-pulse"/>'
        f'</svg></div>',
        unsafe_allow_html=True,
    )


# ==============================
# SIDEBAR
# ==============================

MODES = {
    "Measurements": ":material/tune: Measurements",
    "Voice": ":material/mic: Voice",
}


def sidebar():
    with st.sidebar:
        st.image(str(STYLING / "logo.png"))
        mode = st.radio(
            label="Inspection modes",
            options=list(MODES),
            format_func=MODES.get,
            key="nav",
            label_visibility="collapsed",
        )
        ecg()
    return mode


# ==============================
# INPUT STATE
# ==============================

TYPES = {"L": "Low", "M": "Medium", "H": "High"}

# mean / std: what is "usual" for each reading, in the base unit (first unit).
# dec: decimals shown in the results.
# units: each converter turns the typed value into the base unit.
FEATURES = {
    "air": dict(
        label="Air temperature", step=0.1, mean=300.0, std=2.0, dec=1,
        units={"K": lambda x: x, "°C": lambda x: x + 273.15, "°F": lambda x: (x - 32) * 5 / 9 + 273.15},
    ),
    "process": dict(
        label="Process temperature", step=0.1, mean=310.0, std=1.48, dec=1,
        units={"K": lambda x: x, "°C": lambda x: x + 273.15, "°F": lambda x: (x - 32) * 5 / 9 + 273.15},
    ),
    "rpm": dict(
        label="Rotational speed", step=10.0, mean=1540.0, std=180.0, dec=0,
        units={"rpm": lambda x: x, "rad/s": lambda x: x * 60 / 6.283185307, "Hz": lambda x: x * 60},
    ),
    "torque": dict(
        label="Torque", step=0.5, mean=40.0, std=10.0, dec=1,
        units={"Nm": lambda x: x, "lbf·ft": lambda x: x * 1.35582, "kgf·m": lambda x: x * 9.80665},
    ),
    "wear": dict(
        label="Tool wear", step=1.0, mean=108.0, std=63.3, dec=0,
        units={"min": lambda x: x, "h": lambda x: x * 60, "s": lambda x: x / 60},
    ),
}

# A reading is "in range" when it is within 1.5 standard deviations of the usual value.
RANGE_SIGMA = 1.5
for _c in FEATURES.values():
    _c["typ"] = (_c["mean"] - RANGE_SIGMA * _c["std"], _c["mean"] + RANGE_SIGMA * _c["std"])

DEFAULTS = {
    "ptype": "M",
    **{k: None for k in FEATURES},  # empty fields at start
    **{f"unit_{k}": next(iter(c["units"])) for k, c in FEATURES.items()},
}

# Initialise once, and keep values alive when widgets aren't rendered
# (e.g. after switching to the Voice page and back).
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
    st.session_state[k] = st.session_state[k]
st.session_state.setdefault("checked", {})
st.session_state.setdefault("result", None)
st.session_state.setdefault("alarm_played_for_result", None)
st.session_state.setdefault("history_session_id", uuid.uuid4().hex)

HISTORY_DIR = Path(
    os.environ.get("LOCALAPPDATA", str(Path.home() / ".local" / "share"))
) / "MachineWhisperer"
HISTORY_DB = HISTORY_DIR / "inspection_history.sqlite3"


# ==============================
# ANALYSIS
# ==============================

def anomaly_score(ptype):
    """Return the deployed OCSVM score and frozen-threshold decision."""
    values = {key: st.session_state[key] for key in FEATURES}
    base_values = tuple(
        FEATURES[key]["units"][st.session_state[f"unit_{key}"]](values[key])
        for key in FEATURES
    )
    return cached_anomaly_score(ptype, *base_values)


@st.cache_data(show_spinner=False, max_entries=256)
def cached_possible_causes_v3(ptype, air, process, rpm, torque, wear):
    """Cache cause-pattern estimates for repeated identical readings (schema v2)."""
    raw = pd.DataFrame([{
        "Type": ptype,
        "Air temperature [K]": air,
        "Process temperature [K]": process,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }])
    prediction = predict_possible_failure_causes(raw).iloc[0].to_dict()
    # Normalize to the current display schema even if a module cache has old values.
    cause_names = {
        "TWF": "Tool wear failure",
        "HDF": "Heat dissipation failure",
        "PWF": "Power failure",
        "OSF": "Overstrain failure",
    }
    prediction["possible_causes"] = [
        {
            "code": code,
            "name": name,
            "likelihood": float(prediction.get(f"{code}_score", 0.0)),
            "threshold_supported": bool(
                prediction.get(f"{code}_threshold_supported", False)
            ),
        }
        for code, name in cause_names.items()
    ]
    return prediction


@st.cache_data(show_spinner=False, max_entries=256)
def cached_anomaly_score(ptype, air, process, rpm, torque, wear):
    """Reuse predictions for repeated identical machine readings."""
    raw = pd.DataFrame([{
        "Type": ptype,
        "Air temperature [K]": air,
        "Process temperature [K]": process,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }])
    prediction = predict_anomalies(raw).iloc[0]
    return float(prediction["anomaly_score"]), bool(prediction["is_anomaly"])


@contextmanager
def history_connection():
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(HISTORY_DB)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            signature TEXT NOT NULL,
            inspected_at TEXT NOT NULL,
            machine_type TEXT NOT NULL,
            air_temperature_k REAL NOT NULL,
            process_temperature_k REAL NOT NULL,
            rotational_speed_rpm REAL NOT NULL,
            torque_nm REAL NOT NULL,
            tool_wear_min REAL NOT NULL,
            prediction TEXT NOT NULL,
            anomaly_score REAL NOT NULL,
            twf_score REAL,
            hdf_score REAL,
            pwf_score REAL,
            osf_score REAL
        )"""
    )
    # Migrate existing local databases and isolate each hosted browser session.
    columns = {
        row[1] for row in connection.execute("PRAGMA table_info(inspections)")
    }
    if "session_id" not in columns:
        connection.execute("ALTER TABLE inspections ADD COLUMN session_id TEXT")
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def save_inspection(r, values, cause_result):
    signature = json.dumps(
        [r["ptype"], *(round(values[key], 6) for key in FEATURES)],
        separators=(",", ":"),
    )
    cause_scores = {
        cause["code"]: cause["likelihood"]
        for cause in (cause_result or {}).get("possible_causes", [])
    }
    with history_connection() as connection:
        last_signature = connection.execute(
            "SELECT signature FROM inspections WHERE session_id = ? ORDER BY id DESC LIMIT 1",
            (st.session_state["history_session_id"],),
        ).fetchone()
        if last_signature and last_signature[0] == signature:
            return
        connection.execute(
            """INSERT INTO inspections (
                session_id, signature, inspected_at, machine_type, air_temperature_k,
                process_temperature_k, rotational_speed_rpm, torque_nm,
                tool_wear_min, prediction, anomaly_score, twf_score, hdf_score,
                pwf_score, osf_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                st.session_state["history_session_id"],
                signature,
                datetime.now().astimezone().isoformat(timespec="seconds"),
                r["ptype"], values["air"], values["process"], values["rpm"],
                values["torque"], values["wear"],
                "ANOMALY" if r["is_anomaly"] else "NORMAL", r["score"],
                cause_scores.get("TWF"), cause_scores.get("HDF"),
                cause_scores.get("PWF"), cause_scores.get("OSF"),
            ),
        )


def load_inspection_history():
    if not HISTORY_DB.exists():
        return pd.DataFrame()
    with history_connection() as connection:
        history = pd.read_sql_query(
            """SELECT inspected_at AS Inspected, machine_type AS Type,
                air_temperature_k AS 'Air temp (K)',
                process_temperature_k AS 'Process temp (K)',
                rotational_speed_rpm AS 'Speed (rpm)', torque_nm AS 'Torque (Nm)',
                tool_wear_min AS 'Tool wear (min)', prediction AS Result,
                anomaly_score AS 'Anomaly score', twf_score * 100 AS 'TWF (%)',
                hdf_score * 100 AS 'HDF (%)', pwf_score * 100 AS 'PWF (%)',
                osf_score * 100 AS 'OSF (%)'
                FROM inspections WHERE session_id = ? ORDER BY id DESC""",
            connection,
            params=(st.session_state["history_session_id"],),
        )
    cause_columns = ["TWF (%)", "HDF (%)", "PWF (%)", "OSF (%)"]
    history[cause_columns] = history[cause_columns].fillna("Not calculated")
    return history


def build_history_pdf(history):
    """Build a dependency-free, multi-page PDF inspection report."""
    lines = ["Machine Whisperer - Inspection History"]
    lines.append(f"Generated: {datetime.now().astimezone().isoformat(timespec='minutes')}")
    lines.append("")
    for _, row in history.iterrows():
        lines.append(
            f"{row['Inspected']} | Type {row['Type']} | {row['Result']} | "
            f"Anomaly score {row['Anomaly score']:.3f}"
        )
        lines.append(
            f"Air {row['Air temp (K)']:g} K; process {row['Process temp (K)']:g} K; "
            f"speed {row['Speed (rpm)']:g} rpm; torque {row['Torque (Nm)']:g} Nm; "
            f"wear {row['Tool wear (min)']:g} min"
        )
        causes = [
            f"{code} {row[f'{code} (%)']:.0f}%"
            for code in ("TWF", "HDF", "PWF", "OSF")
            if isinstance(row[f"{code} (%)"], (int, float))
        ]
        lines.append("Cause scores: " + (", ".join(causes) if causes else "not calculated"))
        lines.append("")

    pages = [lines[index:index + 55] for index in range(0, len(lines), 55)] or [[]]
    objects = [None] * (5 + 2 * len(pages))
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    page_ids = [5 + 2 * index for index in range(len(pages))]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[2] = f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("ascii")
    objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    objects[4] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"

    for page_index, page_lines in enumerate(pages):
        page_id = page_ids[page_index]
        content_id = page_id + 1
        commands = ["BT", "/F2 14 Tf", "45 805 Td"]
        for line_index, line in enumerate(page_lines):
            if line_index == 1:
                commands.append("/F1 9 Tf")
            safe_line = line.encode("ascii", errors="replace").decode("ascii")
            wrapped = textwrap.wrap(safe_line, width=105) or [""]
            for part_index, part in enumerate(wrapped):
                escaped = part.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                if line_index or part_index:
                    commands.append("0 -13 Td")
                commands.append(f"({escaped}) Tj")
        commands.append("ET")
        stream = "\n".join(commands).encode("ascii")
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        objects[content_id] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream + b"\nendstream"
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0] * len(objects)
    for object_id in range(1, len(objects)):
        offsets[object_id] = len(pdf)
        pdf.extend(f"{object_id} 0 obj\n".encode("ascii"))
        pdf.extend(objects[object_id])
        pdf.extend(b"\nendobj\n")
    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF".encode("ascii")
    )
    return bytes(pdf)


def inspection_history_panel():
    history = load_inspection_history()
    st.markdown('<div class="fc-title res-title">Inspection history</div>', unsafe_allow_html=True)
    if history.empty:
        st.caption("Completed inspections will appear here.")
        return
    st.dataframe(history, hide_index=True, use_container_width=True)
    csv_data = history.to_csv(index=False).encode("utf-8-sig")
    pdf_data = build_history_pdf(history)
    csv_col, pdf_col, _ = st.columns([1, 1, 3])
    csv_col.download_button(
        "Download CSV", data=csv_data, file_name="machine_inspection_history.csv",
        mime="text/csv", key="download_history_csv", use_container_width=True,
    )
    pdf_col.download_button(
        "Download PDF", data=pdf_data, file_name="machine_inspection_history.pdf",
        mime="application/pdf", key="download_history_pdf", use_container_width=True,
    )


def analyse():
    rows = []
    for k, c in FEATURES.items():
        unit = st.session_state[f"unit_{k}"]
        base = c["units"][unit](st.session_state[k])  # value in the base unit
        z = (base - c["mean"]) / c["std"]
        rows.append(
            dict(
                key=k,
                name=c["label"],
                z=z,
                value=f'{base:.{c["dec"]}f}',
                typical=f'{c["mean"]:g}',
                unit=next(iter(c["units"])),
                above=base >= c["mean"],
            )
        )

    ptype = st.session_state["ptype"]
    score, is_anomaly = anomaly_score(ptype)
    top = sorted(rows, key=lambda r: abs(r["z"]), reverse=True)[:3]
    return dict(score=score, is_anomaly=is_anomaly, top=top, ptype=ptype, n=len(rows))


def reset_values():
    st.session_state.update(DEFAULTS)
    st.session_state["checked"] = {}
    st.session_state["result"] = None
    st.session_state["alarm_played_for_result"] = None
    st.session_state["scenario_preset"] = list(SCENARIO_PRESETS)[0]


SCENARIO_PRESETS = {
    "Normal operation": {
        "ptype": "M", "air": 300.0, "process": 310.0,
        "rpm": 1540.0, "torque": 40.0, "wear": 108.0,
    },
    "Tool wear failure (TWF)": {
        "ptype": "L", "air": 303.4, "process": 312.0,
        "rpm": 1521.0, "torque": 35.9, "wear": 215.0,
    },
    "Heat dissipation failure (HDF)": {
        "ptype": "L", "air": 302.2, "process": 310.6,
        "rpm": 1346.0, "torque": 47.5, "wear": 109.0,
    },
    "Power failure (PWF)": {
        "ptype": "L", "air": 300.5, "process": 310.5,
        "rpm": 2633.0, "torque": 12.2, "wear": 17.0,
    },
    "Overstrain failure (OSF)": {
        "ptype": "L", "air": 300.3, "process": 310.3,
        "rpm": 1362.0, "torque": 60.3, "wear": 206.0,
    },
    "Random failure (RNF)": {
        "ptype": "L", "air": 301.7, "process": 310.9,
        "rpm": 1405.0, "torque": 46.4, "wear": 207.0,
    },
}


def load_scenario_preset():
    """Load selected readings as a starting point, then analyze them live."""
    scenario = st.session_state["scenario_preset"]
    if scenario not in SCENARIO_PRESETS:
        return
    values = SCENARIO_PRESETS[scenario]
    st.session_state.update(values)
    for key, config in FEATURES.items():
        st.session_state[f"unit_{key}"] = next(iter(config["units"]))
    update_live_result()


def update_live_result():
    values = {k: st.session_state[k] for k in FEATURES}
    if any(v is None for v in values.values()):
        st.session_state["checked"] = {}
        st.session_state["result"] = None
        st.session_state["alarm_played_for_result"] = None
    else:
        st.session_state["checked"] = {
            k: (v, st.session_state[f"unit_{k}"]) for k, v in values.items()
        }
        st.session_state["result"] = analyse()
        st.session_state["alarm_played_for_result"] = None


# ==============================
# INPUT CARDS
# ==============================

def type_card():
    with st.container(border=True, key="card_type"):
        st.markdown(
            '<div class="fc-head"><span class="fc-label">Type</span></div>',
            unsafe_allow_html=True,
        )
        st.radio(
            "Type",
            list(TYPES),
            key="ptype",
            horizontal=True,
            format_func=lambda t: f"{t}\n\n{TYPES[t]}",
            label_visibility="collapsed",
            on_change=update_live_result,
        )


def feature_card(key):
    c = FEATURES[key]
    v = st.session_state[key]
    unit = st.session_state[f"unit_{key}"]
    t0, t1 = c["typ"]

    # Colour only after "Run inspection", and only while the value is unchanged
    status = None
    if v is not None and st.session_state["checked"].get(key) == (v, unit):
        status = "ok" if t0 <= c["units"][unit](v) <= t1 else "out"

    badge = ""
    if status:
        badge = (
            f'<span class="fc-badge {status}">'
            f'{"IN RANGE" if status == "ok" else "OUT OF RANGE"}</span>'
        )

    with st.container(border=True, key=f"card_{key}"):
        st.markdown(
            f'<div class="fc-head"><span class="fc-label">{c["label"]}</span>{badge}</div>',
            unsafe_allow_html=True,
        )
        col_in, col_unit = st.columns([3, 2], vertical_alignment="bottom")
        col_in.number_input(
            c["label"],
            key=key,
            value=None,
            step=c["step"],
            format="%g",
            placeholder="Enter value",
            label_visibility="collapsed",
            on_change=update_live_result,
        )
        col_unit.selectbox(
            "Unit",
            list(c["units"]),
            key=f"unit_{key}",
            label_visibility="collapsed",
            on_change=update_live_result,
        )


def measurements():
    row1 = st.columns(3)
    with row1[0]:
        type_card()
    with row1[1]:
        feature_card("air")
    with row1[2]:
        feature_card("process")

    row2 = st.columns(3)
    with row2[0]:
        feature_card("rpm")
    with row2[1]:
        feature_card("torque")
    with row2[2]:
        feature_card("wear")

    scenario_col, _, reset_col = st.columns([1.5, 1.1, 0.8], vertical_alignment="center")
    scenario_col.selectbox(
        "Failure scenario",
        list(SCENARIO_PRESETS),
        key="scenario_preset",
        label_visibility="collapsed",
        on_change=load_scenario_preset,
    )
    reset_col.button("Reset", key="btn_reset", on_click=reset_values, use_container_width=True)


# ==============================
# RESULT CARDS
# ==============================

def results():
    r = st.session_state["result"]
    if not r:
        return

    score = r["score"]
    status = "out" if r["is_anomaly"] else "ok"
    word = "NORMAL" if status == "ok" else "ANOMALY"
    note = (
        "No anomaly was detected for these readings. Continue routine monitoring."
        if status == "ok"
        else "The readings are unusual. Inspect the machine and review the listed measurements."
    )

    st.markdown('<div class="fc-title res-title">Inspection result</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1.2, 1.6])

    with c1:
        with st.container(border=True, key=f"res_pred_{status}"):
            st.markdown(
                '<div class="fc-label">Prediction</div>'
                f'<div class="rs-big {status}">{word}</div>'
                f'<div class="rs-note">{note}</div>',
                unsafe_allow_html=True,
            )

    with c2:
        with st.container(border=True, key="res_score"):
            st.markdown(
                '<div class="fc-label">Anomaly score</div>'
                f'<div class="rs-score"><span class="rs-score-num {status}">{score:.3f}</span>'
                f'<span class="rs-score-of">threshold {THRESHOLD:.3f}</span></div>'
                '<div class="rs-scale"><span>OCSVM anomaly score</span>'
                '<span>Higher score indicates greater anomaly</span></div>',
                unsafe_allow_html=True,
            )

    with c3:
        with st.container(border=True, key="res_params"):
            html = '<div class="fc-label">Most deviating parameters</div>'
            for i, row in enumerate(r["top"], start=1):
                z = row["z"]
                row_status = "ok" if abs(z) <= RANGE_SIGMA else "out"
                z_text = f"{z:+.1f}σ".replace("-", "−")
                width = min(abs(z) / 3, 1) * 100
                direction = "above" if row["above"] else "below"
                html += (
                    '<div class="rp-row">'
                    f'<div class="rp-top"><span class="rp-name">{i}. {row["name"]}</span>'
                    f'<span class="rp-z {row_status}">{z_text}</span></div>'
                    f'<div class="rp-bar"><div class="rp-fill {row_status}" style="width:{width:.1f}%"></div></div>'
                    f'<div class="rp-sub">{row["value"]} {row["unit"]} · {direction} the typical '
                    f'{row["typical"]} {row["unit"]}</div>'
                    '</div>'
                )
            st.markdown(html, unsafe_allow_html=True)
            st.caption(
                "The listed parameters are the sensor readings furthest from their typical values; "
                "they describe unusual measurements and do not prove a specific failure cause."
            )

    values = {
        key: FEATURES[key]["units"][st.session_state[f"unit_{key}"]](st.session_state[key])
        for key in FEATURES
    }
    cause_result = None
    if r["is_anomaly"]:
        with st.spinner("Checking for possible failure patterns..."):
            cause_result = cached_possible_causes_v3(
                r["ptype"], values["air"], values["process"], values["rpm"],
                values["torque"], values["wear"],
            )
        with st.container(border=True, key="cause_estimate"):
            st.markdown(
                '<h3 style="color:#ffffff !important; margin:0 0 0.65rem 0;">'
                "Possible failure cause</h3>",
                unsafe_allow_html=True,
            )
            if cause_result["possible_causes"]:
                st.caption("Estimated failure-pattern scores")
                possible_causes = cause_result["possible_causes"]
                for row_start in range(0, len(possible_causes), 2):
                    cause_columns = st.columns(2)
                    for column, possible_cause in zip(
                        cause_columns, possible_causes[row_start:row_start + 2]
                    ):
                        with column:
                            st.metric(
                                possible_cause["name"],
                                f'{possible_cause["likelihood"] * 100:.0f}%',
                            )
                            if not possible_cause["threshold_supported"]:
                                st.caption("Estimate only; validation did not support a reliable alert cutoff.")
            else:
                st.markdown(
                    '<p style="color:#f2f2f2 !important; font-size:1.05rem;">'
                    "No supported TWF, HDF, PWF or OSF pattern was identified. "
                    "RNF cannot be estimated from sensor readings.</p>",
                    unsafe_allow_html=True,
                )
    else:
        st.success("No anomaly detected in these readings.")

    save_inspection(r, values, cause_result)

    if r["is_anomaly"] and st.session_state["alarm_played_for_result"] != r:
        # Play the alert automatically without leaving a native audio player in the UI.
        alarm_b64 = base64.b64encode((STYLING / "inspection_alarm.wav").read_bytes()).decode("ascii")
        st.markdown(
            f'''<audio autoplay>
                <source src="data:audio/wav;base64,{alarm_b64}" type="audio/wav">
            </audio>''',
            unsafe_allow_html=True,
        )
        st.session_state["alarm_played_for_result"] = r


# ==============================
# PAGE
# ==============================

load_css("style.css")
st.markdown(
    """<style>
    [data-testid="stAlert"] { color: #f5f5f5; }
    [data-testid="stAlert"] p { color: #f5f5f5 !important; }
    [data-testid="stCaptionContainer"] p { color: #d8d8d8 !important; }
    .st-key-cause_estimate,
    .st-key-cause_estimate h3,
    .st-key-cause_estimate [data-testid="stMetricLabel"] *,
    .st-key-cause_estimate [data-testid="stMetricValue"] *,
    .st-key-cause_estimate [data-testid="stCaptionContainer"] p {
        color: #ffffff !important;
    }
    </style>""",
    unsafe_allow_html=True,
)
mode = sidebar()

@st.cache_data(show_spinner=False)
def machine_image_base64():
    return base64.b64encode((STYLING / "picml.png").read_bytes()).decode()


machine_b64 = machine_image_base64()
st.markdown(
    f"""
    <div class="machine-image"
         style="background-image: url('data:image/jpeg;base64,{machine_b64}');">
    </div>
    """,
    unsafe_allow_html=True,
)

if mode == "Measurements":
    st.markdown(
        """
        <div class="section-heading">
            <div class="section-eyebrow">PREDICTIVE MAINTENANCE</div>
            <div class="section-title">Inspect with measurements</div>
            <div class="section-description">
                Enter your machine readings to assess its condition
                and detect potential anomalies.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    measurements()
    results()
    inspection_history_panel()

else:
    st.title("Voice inspection coming soon")
