"""
app.py - Procurement Approval Delay Analysis
============================================
Run with:   streamlit run app.py

Workflow-analytics dashboard for procurement event logs
(Purchase Request -> Approval -> Purchase Order -> Receipt -> Invoice).

What it does
  1. Loads one of three preset datasets from ./data (generated on demand if a file is
     missing) or an uploaded CSV, and parses timestamps safely.
  2. Reconstructs the chronological path of every request, including reopen cycles.
  3. Computes stage-to-stage durations wherever both timestamps exist.
  4. Applies explicit rule checks for missing / out-of-sequence / unclosed stages.
  5. Compares turnaround, delay and flag rates, and bottlenecks by department / category.
  6. Offers a Single Request Inspector for drill-down.

Conventions used throughout
  * "Logged order" = the numeric part of event_id (system audit-log order).
  * Events are sorted chronologically by timestamp. An event with a missing
    timestamp keeps its logged position (it sits right after the previous
    logged event), so it never disappears or crashes the sort.
  * A reopen marker is an event with stage == "Reopened" OR status == "Reopened".
    Each marker closes the current "cycle"; the next events belong to cycle + 1.
"""
from __future__ import annotations

import inspect
import io
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
# All paths are relative to this file so the app runs locally AND on Streamlit Community Cloud
APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"

# Preset datasets shown in the sidebar. `profile` is the generate_data.py profile used to
# (re)create the CSV if the file is missing from disk.
PRESETS = {
    "Baseline Messy Logs": {
        "file": "procurement_logs.csv", "profile": "baseline",
        "desc": "Balanced mix of missing timestamps, reopens, skipped stages and unclosed requests."},
    "High-Delay & Reopen Heavy": {
        "file": "high_reopen_logs.csv", "profile": "high_reopen",
        "desc": "Many reopen loops and slow approvals in Mechanical / Electronics and "
                "Lab Equipment / Maintenance - delay spikes stand out."},
    "Clean Low-Issue Logs": {
        "file": "clean_logs.csv", "profile": "clean",
        "desc": "Mostly complete timestamps, few skipped steps and fast turnaround - a contrast dataset."},
}
CUSTOM_LABEL = "Custom CSV upload"
REQUIRED_COLUMNS = ["event_id", "request_id", "department", "category",
                    "stage", "event_timestamp", "status", "remarks"]

STAGES = ["Purchase Request", "Approval", "Purchase Order", "Receipt", "Invoice"]
STAGE_RANK = {s: i for i, s in enumerate(STAGES)}
REOPEN = "Reopened"
STAGE_LOOKUP = {s.lower(): s for s in STAGES + [REOPEN]}  # case-insensitive stage matching

# Order used when plotting stage-to-stage "bottleneck groups"
GROUP_ORDER = [f"{a} → {b}" for a, b in zip(STAGES[:-1], STAGES[1:])] + [
    "Rework / reopen loop", "Skipped stage", "Out-of-sequence", "Other"]

FLAG_TYPES = ["Missing transition", "Out of sequence", "Unclosed", "Data quality"]

# Visual identity (dark, high-contrast)
PALETTE = ["#4C9AFF", "#F59E0B", "#34D399", "#F472B6", "#A78BFA", "#F87171", "#22D3EE", "#FBBF24"]
FLAG_COLORS = {"Missing transition": "#F87171", "Out of sequence": "#F59E0B",
               "Unclosed": "#A78BFA", "Data quality": "#22D3EE"}


def show_chart(fig: go.Figure) -> None:
    """Render a Plotly figure full-width inside a bordered card (any Streamlit version).
    theme=None lets our own Plotly template (see apply_plotly_theme) control the colours."""
    title = fig.layout.title.text
    if title and "<br>" not in title and len(title) > 42:  # wrap long titles onto two lines
        fig.update_layout(title_text="<br>".join(textwrap.wrap(title, 42)), margin_t=85)
    with st.container(border=True):
        if "width" in inspect.signature(st.plotly_chart).parameters:
            st.plotly_chart(fig, width="stretch", theme=None)
        else:  # older Streamlit
            st.plotly_chart(fig, use_container_width=True, theme=None)


def apply_plotly_theme() -> None:
    """
    Dark Plotly template shared by every chart. Chart cards get a solid dark background
    from the CSS below, so the light text stays readable whatever theme the viewer picks.
    automargin on both axes makes Plotly grow the margin to fit long tick labels.
    """
    tpl = go.layout.Template(pio.templates["plotly_dark"])
    tpl.layout.update(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE, margin=dict(l=20, r=20, t=60, b=20),
        title=dict(font=dict(size=15), x=0, xanchor="left"),
        font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=12),
        xaxis=dict(automargin=True), yaxis=dict(automargin=True))
    pio.templates["procurement"] = tpl
    pio.templates.default = "procurement"


def wrap_path(path: str, width: int = 34) -> str:
    """Break a long 'A → B → C' path into short lines (<br>) so tick labels never clip."""
    lines, cur = [], ""
    for node in path.split(" → "):
        candidate = f"{cur} → {node}" if cur else node
        if cur and len(candidate) + 2 > width:  # +2 leaves room for the trailing arrow
            lines.append(cur + " →")
            cur = node
        else:
            cur = candidate
    lines.append(cur)
    return "<br>".join(lines)


def section(title: str, caption: str = "") -> None:
    """Section header with an accent bar - gives every tab a clear visual hierarchy."""
    cap = f"<p>{caption}</p>" if caption else ""
    st.markdown(f'<div class="section"><h3>{title}</h3>{cap}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# 1. Loading & cleaning
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def read_csv(file_bytes: bytes | None, path: str) -> pd.DataFrame:
    """Read the uploaded bytes, or the bundled CSV. Everything is read as text first."""
    source = io.BytesIO(file_bytes) if file_bytes is not None else path
    df = pd.read_csv(source, dtype=str, encoding="utf-8-sig", encoding_errors="replace")
    df.columns = [str(c).strip().lower() for c in df.columns]  # tolerate "Stage " / "STAGE"
    return df


@st.cache_data(show_spinner="Preparing sample dataset…")
def load_preset(filename: str, profile: str) -> pd.DataFrame:
    """
    Load a preset CSV from ./data. If the file is missing (or unreadable) it is generated
    on demand with generate_data.py, so a fresh clone / deployment never crashes.
    """
    path = DATA_DIR / filename
    if path.exists():
        try:
            return read_csv(None, str(path))
        except Exception:
            pass  # empty/corrupt file -> fall through and regenerate it
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import generate_data  # local module, no external dependencies
    df = generate_data.generate(profile=profile)
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    except OSError:
        pass  # read-only file system: keep using the in-memory copy
    return df.fillna("")


def parse_timestamps(raw: pd.Series) -> pd.Series:
    """
    Safely parse timestamps: blanks / junk ("TBD") become NaT instead of crashing.
    `utc=True` copes with mixed timezones; the tz is dropped afterwards so all
    times are comparable naive datetimes.
    """
    try:
        parsed = pd.to_datetime(raw, errors="coerce", utc=True, format="mixed")
    except (TypeError, ValueError):  # pandas < 2.0 has no format="mixed"
        parsed = pd.to_datetime(raw, errors="coerce", utc=True)
    return parsed.dt.tz_localize(None)


def prepare_events(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, clean text, parse timestamps, order events, assign cycles."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required column(s): {', '.join(missing_cols)}")

    df = raw[REQUIRED_COLUMNS].copy()
    for col in REQUIRED_COLUMNS:
        df[col] = df[col].fillna("").astype(str).str.strip()
    df = df[df["request_id"] != ""].copy()  # cannot group events without a request id
    if df.empty:
        raise ValueError("No rows with a request_id were found.")

    df["department"] = df["department"].replace("", "Unknown")
    df["category"] = df["category"].replace("", "Unknown")
    df["stage"] = df["stage"].map(lambda s: STAGE_LOOKUP.get(s.lower(), s or "Unknown"))

    # Timestamps: keep the raw text so we can tell "blank" from "unparseable"
    df["ts_raw"] = df["event_timestamp"]
    df["event_timestamp"] = parse_timestamps(df["ts_raw"])

    # Reopen marker: stage == "Reopened" OR status == "Reopened"
    df["is_reopen"] = (df["stage"] == REOPEN) | (df["status"].str.lower() == "reopened")

    # Logged order = trailing digits of event_id (falls back to file row order)
    df["row_no"] = np.arange(len(df))
    num = pd.to_numeric(df["event_id"].str.extract(r"(\d+)\s*$")[0], errors="coerce")
    df["log_seq"] = num.fillna(df["row_no"])

    # Chronological order with missing timestamps pinned to their logged position:
    #   fill gaps forward (then backward) *within each request* in logged order,
    #   then sort by that filled time, breaking ties by logged order.
    df = df.sort_values(["request_id", "log_seq", "row_no"], kind="stable")
    df["ts_fill"] = df.groupby("request_id")["event_timestamp"].ffill()
    df["ts_fill"] = df.groupby("request_id")["ts_fill"].bfill()
    df = df.sort_values(["request_id", "ts_fill", "log_seq", "row_no"],
                        kind="stable", na_position="last")
    df["seq"] = df.groupby("request_id").cumcount() + 1

    # Cycle number = 1 + number of reopen markers strictly before this event
    reopen_int = df["is_reopen"].astype(int)
    df["cycle"] = reopen_int.groupby(df["request_id"]).cumsum() - reopen_int + 1
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2. Path reconstruction, durations & rule checks (per request)
# --------------------------------------------------------------------------- #
def node_label(stage: str, is_reopen: bool, missing_ts: bool = False) -> str:
    """Human-readable label of one event inside a path string."""
    if stage == REOPEN:
        label = "⟲ Reopened"
    elif is_reopen:
        label = f"{stage} (reopened)"
    else:
        label = stage
    return f"{label} ⚠" if missing_ts else label


def step_type_of(a, b) -> str:
    """Classify the move from event `a` to the next event `b`."""
    ra, rb = STAGE_RANK.get(a.stage), STAGE_RANK.get(b.stage)
    if a.is_reopen or b.stage == REOPEN:
        return "Rework"            # leaving or entering a reopen loop
    if ra is None or rb is None:
        return "Other"
    if rb == ra + 1:
        return "Forward"
    if rb > ra + 1:
        return "Skip"
    return "Out-of-sequence"       # same stage again or going backwards without a reopen


def analyze_request(rid: str, g: pd.DataFrame):
    """
    Walk one request's ordered events and return (summary, steps, flags).

    Rule checks (each emits a flag with an exact reason):
      * Approval without prior Purchase Request
      * Purchase Order without prior Approval (since the last reopen)
      * Receipt without prior Purchase Order
      * Invoice without prior Receipt
      * Out-of-sequence stage (earlier/same stage again without a reopen)
      * Reopen that does not loop back to Approval or Purchase Request
      * Unclosed: workflow ends before Invoice, or ends on a reopen
      * Data quality: missing/unparseable timestamp, unknown stage
    """
    rows = list(g.itertuples(index=False))
    flags: list[dict] = []

    def add(flag_type, rule, reason, row):
        flags.append({"request_id": rid, "event_id": row.event_id, "seq": row.seq,
                      "stage": row.stage, "flag_type": flag_type,
                      "rule": rule, "reason": reason})

    seen_request = seen_po = seen_receipt = False
    seen_any_approval = approved_valid = False   # approved_valid resets on reopen
    prev_stage = None
    reset_since_reopen = False   # True right after a reopen: lower stages are legitimate again
    pending_loopback = None      # the reopen event we are waiting to see "looped back"

    for r in rows:
        st_name = r.stage

        # --- data-quality checks -------------------------------------------
        if pd.isna(r.event_timestamp):
            why = (f"unparseable timestamp '{r.ts_raw}'" if r.ts_raw
                   else "blank timestamp")
            add("Data quality", "Missing timestamp",
                f"{st_name} event {r.event_id} has a {why}.", r)
        if st_name not in STAGE_RANK and st_name != REOPEN:
            add("Data quality", "Unknown stage",
                f"Stage '{st_name}' is not one of the expected procurement stages.", r)

        # --- stage events (a status-only reopen on a stage counts here too) ---
        if st_name in STAGE_RANK:
            if pending_loopback is not None:
                if st_name not in ("Approval", "Purchase Request"):
                    add("Missing transition", "Reopen without loop-back",
                        f"Reopened at step {pending_loopback.seq} but the next stage was "
                        f"'{st_name}' (expected Approval or Purchase Request).", r)
                pending_loopback = None

            # Out-of-sequence: same/earlier stage again with no reopen in between
            if prev_stage is not None and not reset_since_reopen:
                if STAGE_RANK[st_name] < STAGE_RANK[prev_stage]:
                    add("Out of sequence", "Stage out of order",
                        f"'{st_name}' recorded after '{prev_stage}' without a reopen.", r)
                elif st_name == prev_stage:
                    add("Out of sequence", "Repeated stage",
                        f"'{st_name}' recorded twice in a row without a reopen.", r)

            # Missing-transition prerequisites
            if st_name == "Approval" and not seen_request:
                add("Missing transition", "Approval without Purchase Request",
                    "Approval has no prior Purchase Request.", r)
            elif st_name == "Purchase Order" and not approved_valid:
                extra = (" (the earlier approval was reopened and never re-granted)"
                         if seen_any_approval else "")
                add("Missing transition", "Purchase Order without Approval",
                    f"Purchase Order has no prior Approval{extra}.", r)
            elif st_name == "Receipt" and not seen_po:
                add("Missing transition", "Receipt without Purchase Order",
                    "Receipt has no prior Purchase Order.", r)
            elif st_name == "Invoice" and not seen_receipt:
                add("Missing transition", "Invoice without Receipt",
                    "Invoice has no prior Receipt.", r)

            # Update state
            seen_request |= st_name == "Purchase Request"
            seen_po |= st_name == "Purchase Order"
            seen_receipt |= st_name == "Receipt"
            if st_name == "Approval":
                seen_any_approval = True
                approved_valid = not r.is_reopen   # an approval that was reopened is not a grant
            prev_stage = st_name
            reset_since_reopen = False

        # --- reopen marker (separate event or status on a stage event) ----------
        if r.is_reopen:
            approved_valid = False        # approval must be obtained again
            reset_since_reopen = True
            pending_loopback = r

    last = rows[-1]
    stage_events = [r for r in rows if r.stage in STAGE_RANK]
    final_stage = stage_events[-1].stage if stage_events else None

    # --- unclosed checks -----------------------------------------------------
    if pending_loopback is not None:
        add("Unclosed", "Reopened, never resubmitted",
            f"Reopened at step {pending_loopback.seq} with no later Approval or "
            "Purchase Request.", last)
    if final_stage != "Invoice":
        add("Unclosed", "No Invoice (workflow unclosed)",
            f"Workflow ends at '{final_stage or 'no stage'}' with no Invoice recorded.", last)

    # --- steps: duration between consecutive events ---------------------------
    steps = []
    for a, b in zip(rows[:-1], rows[1:]):
        t1, t2 = a.event_timestamp, b.event_timestamp
        if pd.notna(t1) and pd.notna(t2):
            hours, dstatus = (t2 - t1).total_seconds() / 3600, "OK"
        else:
            hours = np.nan
            dstatus = ("Missing both timestamps" if pd.isna(t1) and pd.isna(t2)
                       else "Missing start timestamp" if pd.isna(t1)
                       else "Missing end timestamp")
        stype = step_type_of(a, b)
        trans = f"{a.stage} → {b.stage}"
        group = {"Forward": trans, "Rework": "Rework / reopen loop", "Skip": "Skipped stage",
                 "Out-of-sequence": "Out-of-sequence"}.get(stype, "Other")
        steps.append({
            "request_id": rid, "cycle": a.cycle, "from_seq": a.seq, "to_seq": b.seq,
            "from_event": a.event_id, "to_event": b.event_id,
            "from_stage": a.stage, "to_stage": b.stage, "transition": trans,
            "step_type": stype, "bottleneck_group": group,
            "start_ts": t1, "end_ts": t2, "duration_hours": hours,
            "duration_days": hours / 24 if pd.notna(hours) else np.nan,
            "duration_status": dstatus,
        })

    # --- request-level turnaround metrics -------------------------------------
    valid = g.dropna(subset=["event_timestamp"])
    pr = valid[valid["stage"] == "Purchase Request"]
    if len(pr):
        start, basis = pr["event_timestamp"].min(), "Purchase Request"
    elif len(valid):
        start, basis = valid["event_timestamp"].min(), "First available event"
    else:
        start, basis = pd.NaT, "none"
    inv = valid[valid["stage"] == "Invoice"]
    end = inv["event_timestamp"].max() if len(inv) else pd.NaT
    appr = valid[(valid["stage"] == "Approval") & (~valid["is_reopen"])]
    appr_ts = appr["event_timestamp"].max() if len(appr) else pd.NaT  # FINAL approval

    def hours_between(t1, t2):
        if pd.isna(t1) or pd.isna(t2) or t2 < t1:
            return np.nan
        return (t2 - t1).total_seconds() / 3600

    turnaround_h = hours_between(start, end)
    reopen_count = int(g["is_reopen"].sum())
    n_transition = sum(f["flag_type"] != "Data quality" for f in flags)

    summary = {
        "request_id": rid,
        "department": g["department"].replace("Unknown", np.nan).mode().iloc[0]
        if g["department"].ne("Unknown").any() else "Unknown",
        "category": g["category"].replace("Unknown", np.nan).mode().iloc[0]
        if g["category"].ne("Unknown").any() else "Unknown",
        "n_events": len(g),
        "reopen_count": reopen_count, "has_reopen": reopen_count > 0,
        "n_cycles": reopen_count + 1,
        "path": " → ".join(node_label(r.stage, r.is_reopen, pd.isna(r.event_timestamp))
                           for r in rows),
        "path_pattern": " → ".join(node_label(r.stage, r.is_reopen) for r in rows),
        "final_stage": final_stage or "None",
        "is_complete": final_stage == "Invoice" and pending_loopback is None,
        "request_start": start, "start_basis": basis, "request_end": end,
        "turnaround_hours": turnaround_h, "turnaround_days": turnaround_h / 24,
        "approval_delay_hours": hours_between(start, appr_ts),
        "missing_ts_events": int(g["event_timestamp"].isna().sum()),
        "has_missing_ts": bool(g["event_timestamp"].isna().any()),
        "n_flags": len(flags), "n_transition_flags": n_transition,
        "has_transition_flag": n_transition > 0,
        "flag_rules": "; ".join(dict.fromkeys(f["rule"] for f in flags)),
    }
    return summary, steps, flags


@st.cache_data(show_spinner="Reconstructing approval paths…")
def build_analysis(raw: pd.DataFrame):
    """Run the full pipeline. Returns (events, requests, steps, flags) DataFrames."""
    events = prepare_events(raw)
    summaries, all_steps, all_flags = [], [], []
    for rid, g in events.groupby("request_id", sort=True):
        s, st_rows, fl = analyze_request(rid, g)
        summaries.append(s)
        all_steps += st_rows
        all_flags += fl

    requests = pd.DataFrame(summaries)
    step_cols = ["request_id", "cycle", "from_seq", "to_seq", "from_event", "to_event",
                 "from_stage", "to_stage", "transition", "step_type", "bottleneck_group",
                 "start_ts", "end_ts", "duration_hours", "duration_days", "duration_status"]
    flag_cols = ["request_id", "event_id", "seq", "stage", "flag_type", "rule", "reason"]
    steps = pd.DataFrame(all_steps, columns=step_cols)
    flags = pd.DataFrame(all_flags, columns=flag_cols)

    # Attach department/category to steps and flags for grouping
    dims = requests[["request_id", "department", "category"]]
    steps = steps.merge(dims, on="request_id", how="left")
    flags = flags.merge(dims, on="request_id", how="left")
    return events, requests, steps, flags


# --------------------------------------------------------------------------- #
# 3. Small helpers for the UI
# --------------------------------------------------------------------------- #
def fmt(x, digits=1, suffix="") -> str:
    return "—" if pd.isna(x) else f"{x:,.{digits}f}{suffix}"


def pct(x) -> str:
    return "—" if pd.isna(x) else f"{x * 100:.0f}%"


def table(df: pd.DataFrame) -> None:
    st.dataframe(df, hide_index=True)


def group_summary(req: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per department/category KPIs."""
    return req.groupby(by).agg(
        requests=("request_id", "count"),
        complete_rate=("is_complete", "mean"),
        median_turnaround_days=("turnaround_days", "median"),
        mean_turnaround_days=("turnaround_days", "mean"),
        median_approval_delay_hours=("approval_delay_hours", "median"),
        delay_rate=("delay_flag", "mean"),
        reopen_rate=("has_reopen", "mean"),
        transition_flag_rate=("has_transition_flag", "mean"),
        missing_ts_rate=("has_missing_ts", "mean"),
    ).reset_index()


def bar(df, x, y, title, y_label, percent=False, color=None):
    """Consistent bar chart with value labels."""
    d = df.copy()
    if percent:
        d[y] = d[y] * 100
    fig = px.bar(d, x=x, y=y, text=y, title=title, color=color or x,
                 hover_data={"requests": True} if "requests" in d else None,
                 labels={y: y_label})
    fig.update_traces(texttemplate="%{text:.1f}" + ("%" if percent else ""),
                      textposition="outside", cliponaxis=False)
    fig.update_layout(showlegend=False, margin=dict(t=50, b=10))
    ymax = d[y].max()
    if pd.notna(ymax) and ymax > 0:  # headroom so outside labels never touch the title
        fig.update_yaxes(range=[0, ymax * 1.22])
    return fig


# --------------------------------------------------------------------------- #
# 4. Streamlit UI
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Procurement Approval Delay Analysis",
                   page_icon="📦", layout="wide", initial_sidebar_state="expanded")
apply_plotly_theme()

# ---- Styling: card spacing, metric cards, tabs, section headers ---------------- #
# Colours are translucent greys so the cards look right on the dark theme
# (configured in .streamlit/config.toml) and stay readable if a viewer switches theme.
st.markdown("""
<style>
/* ---- page rhythm ---------------------------------------------------------- */
.block-container {padding-top: 2.2rem; padding-bottom: 3.5rem; max-width: 1500px;}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {gap: 1.2rem;}
.hero h1 {font-size: 2.05rem; font-weight: 750; letter-spacing: -0.02em; margin: 0; padding: 0;}
.hero p {opacity: .72; margin: .3rem 0 .9rem 0; font-size: 1rem;}
.pill {display: inline-block; padding: .2rem .75rem; margin: 0 .4rem .5rem 0; border-radius: 999px;
       font-size: .78rem; font-weight: 600; letter-spacing: .01em;
       border: 1px solid rgba(76,154,255,.5); background: rgba(76,154,255,.14); color: #8DBBFF;}
.pill.muted {border-color: rgba(128,128,128,.35); background: rgba(128,128,128,.12); color: inherit;}

/* ---- section headers ------------------------------------------------------ */
.section {margin: 1.6rem 0 .5rem 0; padding-left: .8rem; border-left: 4px solid #4C9AFF;}
.section h3 {margin: 0; padding: 0; font-size: 1.15rem; font-weight: 700;}
.section p {margin: .15rem 0 0 0; opacity: .65; font-size: .88rem;}
.kpi-label {margin: .6rem 0 0 0; font-size: .76rem; font-weight: 700; letter-spacing: .08em;
       text-transform: uppercase; opacity: .55;}

/* ---- metric cards: wrap instead of truncating ----------------------------- */
/* Rows of metrics become a grid: 3 cards per row on laptops, 6 on wide screens. */
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) {
    display: grid !important; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.1rem;}
@media (min-width: 1750px) {
    div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) {
        grid-template-columns: repeat(6, minmax(0, 1fr));}}
@media (max-width: 640px) {
    div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) {
        grid-template-columns: repeat(2, minmax(0, 1fr));}}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"] {
    width: auto !important; min-width: 0 !important; flex: initial !important;}
div[data-testid="stMetric"] {background: rgba(128,128,128,.09); border: 1px solid rgba(128,128,128,.28);
       border-radius: 12px; padding: 1rem 1.15rem; min-height: 7rem; box-sizing: border-box;
       height: 100%; overflow: visible;}
/* Streamlit clamps metric text to one line with an ellipsis - undo that. */
div[data-testid="stMetric"] .stMarkdownEllipsis,
div[data-testid="stMetricLabel"] *, div[data-testid="stMetricValue"] * {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
    -webkit-line-clamp: unset !important; max-width: 100% !important;
    overflow-wrap: break-word; word-break: normal;}
div[data-testid="stMetricLabel"] p {font-size: .74rem; line-height: 1.35; text-transform: uppercase;
       letter-spacing: .05em; opacity: .72; margin: 0;}
div[data-testid="stMetricValue"] p {font-size: clamp(1.25rem, 1.05vw + .95rem, 1.7rem); font-weight: 700;
       line-height: 1.2; margin: .15rem 0 0 0;}

/* ---- tabs: roomy, never clipped; wrap to a second row on narrow screens ---- */
[data-testid="stTabs"] {margin-top: .8rem;}
[role="tablist"] {flex-wrap: wrap !important; overflow: visible !important; gap: .35rem .5rem;
       border-bottom: 1px solid rgba(128,128,128,.28); padding-bottom: 0;}
[role="tab"] {padding: .7rem 1.3rem !important; margin: 0 !important; white-space: nowrap;
       border-bottom: 3px solid transparent; border-radius: 8px 8px 0 0; height: auto !important;}
[role="tab"] p {font-size: 1rem !important; font-weight: 600; margin: 0;}
[role="tab"][aria-selected="true"] {border-bottom-color: #4C9AFF; background: rgba(76,154,255,.10);}
[role="tab"]:hover {background: rgba(128,128,128,.12);}
.react-aria-SelectionIndicator, [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {
       display: none !important;}                      /* we draw our own underline above */
[data-testid="stTabPanel"], [data-baseweb="tab-panel"] {padding-top: 1.4rem !important;}

/* ---- chart cards & sidebar ------------------------------------------------ */
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 12px; background: #131922;
       border: 1px solid rgba(255,255,255,.10) !important;}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.22);}
section[data-testid="stSidebar"] h2 {font-size: 1.05rem; text-transform: uppercase; letter-spacing: .06em;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>📦 Procurement Approval Delay Analysis</h1>'
            '<p>Reconstructs request paths, reopen cycles and stage delays from raw event logs.</p></div>',
            unsafe_allow_html=True)

# ---- Data source: 3 presets + custom upload -------------------------------------- #
with st.sidebar:
    st.header("Dataset")
    choice = st.radio("Dataset", list(PRESETS) + [CUSTOM_LABEL], label_visibility="collapsed")
    uploaded = None
    if choice == CUSTOM_LABEL:
        uploaded = st.file_uploader("Upload a CSV", type="csv")
        st.caption("Required columns: " + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS))
        template = ",".join(REQUIRED_COLUMNS) + (
            "\nEVT-00001,PR-0001,CSE,IT Hardware,Purchase Request,2026-01-05 10:30:00,Submitted,Quotation attached\n")
        st.download_button("Download CSV template", template, "procurement_template.csv", "text/csv")
    else:
        st.caption(PRESETS[choice]["desc"])

if choice == CUSTOM_LABEL and uploaded is None:
    st.info("Upload a CSV in the sidebar to analyse your own logs, or pick one of the preset datasets.")
    st.stop()

# ---- Load + validate (friendly errors, never a traceback) ------------------------- #
try:
    if choice == CUSTOM_LABEL:
        raw_df = read_csv(uploaded.getvalue(), "")
    else:
        raw_df = load_preset(PRESETS[choice]["file"], PRESETS[choice]["profile"])
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
if missing_cols:
    st.error("**This CSV is missing required column(s):** " + ", ".join(f"`{c}`" for c in missing_cols))
    st.markdown("**Columns found:** " + (", ".join(f"`{c}`" for c in raw_df.columns) or "none"))
    st.markdown("**Columns required:** " + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS))
    st.stop()

try:
    events, requests, steps, flags = build_analysis(raw_df)
except Exception as exc:
    st.error(f"Could not process the file: {exc}")
    st.stop()

dataset_name = choice if uploaded is None else f"Custom: {uploaded.name}"
ds_key = f"{dataset_name}|{len(raw_df)}"  # widget keys: filters reset when the dataset changes
st.markdown(
    f'<span class="pill">Dataset: {dataset_name}</span>'
    f'<span class="pill muted">{len(raw_df):,} events</span>'
    f'<span class="pill muted">{len(requests):,} requests</span>',
    unsafe_allow_html=True)

with st.sidebar:
    # ---- Filters ---------------------------------------------------------- #
    st.header("Filters")
    depts = st.multiselect("Department", sorted(requests["department"].unique()),
                           default=sorted(requests["department"].unique()),
                           key=f"dept|{ds_key}")
    cats = st.multiselect("Category", sorted(requests["category"].unique()),
                          default=sorted(requests["category"].unique()),
                          key=f"cat|{ds_key}")

    date_range, keep_undated = None, True
    starts = requests["request_start"].dropna()
    if len(starts):
        date_range = st.date_input("Request start date", (starts.min().date(), starts.max().date()),
                                   min_value=starts.min().date(), max_value=starts.max().date(),
                                   key=f"dates|{ds_key}")
        keep_undated = st.checkbox("Include requests with no valid timestamp", value=True)

    # ---- Thresholds & units ------------------------------------------------- #
    st.header("Delay thresholds")
    sla_approval = st.slider("Approval SLA (hours)", 12, 240, 72, 12,
                             help="Start → final Approval longer than this counts as delayed.")
    sla_total = st.slider("Total turnaround SLA (days)", 5, 90, 30, 1,
                          help="Purchase Request → Invoice longer than this counts as delayed.")
    unit = st.radio("Stage duration unit", ["Hours", "Days"], horizontal=True)

dcol = "duration_hours" if unit == "Hours" else "duration_days"
ulabel = unit.lower()

# Apply filters
mask = requests["department"].isin(depts) & requests["category"].isin(cats)
if date_range is not None and len(date_range) == 2:
    d0, d1 = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
    in_range = requests["request_start"].between(d0, d1)
    mask &= in_range | (requests["request_start"].isna() & keep_undated)
req = requests[mask].copy()
if req.empty:
    st.warning("No requests match the current filters.")
    st.stop()

ids = set(req["request_id"])
steps_f = steps[steps["request_id"].isin(ids)]
flags_f = flags[flags["request_id"].isin(ids)]
events_f = events[events["request_id"].isin(ids)]

# Delay flags depend on the sidebar thresholds, so they are computed after caching
req["approval_delayed"] = req["approval_delay_hours"] > sla_approval
req["turnaround_delayed"] = req["turnaround_days"] > sla_total
req["delayed"] = req["approval_delayed"] | req["turnaround_delayed"]
measurable = req["approval_delay_hours"].notna() | req["turnaround_days"].notna()
# delay_flag: 1/0 where measurable, NaN otherwise (so unmeasurable requests don't dilute the rate)
req["delay_flag"] = np.where(measurable, req["delayed"].astype(float), np.nan)

tab_over, tab_bn, tab_cmp, tab_flags, tab_insp, tab_data = st.tabs(
    ["Overview", "Stage bottlenecks", "Department / Category comparison",
     "Transition flags", "Single Request Inspector", "Data & paths"])

# ---- Overview ---------------------------------------------------------------- #
with tab_over:
    section("Key metrics", "Throughput, delay and workflow quality for the current filters.")
    st.markdown('<div class="kpi-label">Throughput & delay</div>', unsafe_allow_html=True)
    c = st.columns(6, gap="medium")
    c[0].metric("Requests", f"{len(req):,}")
    c[1].metric("Events", f"{len(events_f):,}")
    c[2].metric("Completed (Invoice)", pct(req["is_complete"].mean()))
    c[3].metric("Median turnaround", fmt(req["turnaround_days"].median(), 1, " d"))
    c[4].metric("Median approval delay", fmt(req["approval_delay_hours"].median(), 1, " h"))
    c[5].metric("Delay rate", pct(req["delay_flag"].mean()),
                help="Share of measurable requests breaching the approval or total SLA.")
    st.markdown('<div class="kpi-label">Rework & data quality</div>', unsafe_allow_html=True)
    c = st.columns(6, gap="medium")
    c[0].metric("Reopened requests", pct(req["has_reopen"].mean()))
    c[1].metric("Avg reopens (if reopened)",
                fmt(req.loc[req["has_reopen"], "reopen_count"].mean(), 2))
    c[2].metric("Transition-flagged", pct(req["has_transition_flag"].mean()))
    c[3].metric("Requests w/ missing timestamp", pct(req["has_missing_ts"].mean()))
    c[4].metric("Events missing timestamp", pct(events_f["event_timestamp"].isna().mean()))
    c[5].metric("Turnaround measurable", f"{int(req['turnaround_days'].notna().sum())} req",
                help="Requests with a valid start and a valid Invoice timestamp.")

    section("Turnaround & paths", "How long requests take and which routes they follow.")
    left, right = st.columns(2, gap="medium")
    with left:
        t = req.dropna(subset=["turnaround_days"])
        if len(t):
            fig = px.histogram(t, x="turnaround_days", nbins=25, color="department",
                               title="Total turnaround (Purchase Request → Invoice)",
                               labels={"turnaround_days": "Turnaround (days)"})
            fig.add_vline(x=sla_total, line_dash="dash", line_color="red",
                          annotation_text="SLA")
            fig.update_layout(height=560)  # same height as the paths chart next to it
            show_chart(fig)
        else:
            st.info("No request has both a valid start and Invoice timestamp.")
    with right:
        pat = req["path_pattern"].value_counts().head(8).reset_index()
        pat.columns = ["path", "requests"]
        pat["label"] = pat["path"].map(wrap_path)   # multi-line labels instead of clipped ones
        fig = px.bar(pat.iloc[::-1], x="requests", y="label", orientation="h",
                     title="Most common reconstructed paths", text="requests",
                     hover_name="path", hover_data={"label": False, "requests": True})
        fig.update_yaxes(automargin=True, title=None, tickfont=dict(size=12))
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(range=[0, pat["requests"].max() * 1.15])  # room for the value labels
        fig.update_layout(height=560)
        show_chart(fig)

    rule_counts = (flags_f.groupby(["rule", "flag_type"]).size()
                   .rename("flags").reset_index().sort_values("flags"))
    if len(rule_counts):
        section("Rule flags", "Every workflow anomaly detected, grouped by rule.")
        fig = px.bar(rule_counts, x="flags", y="rule", color="flag_type", orientation="h",
                     title="Flags by rule", text="flags", color_discrete_map=FLAG_COLORS,
                     category_orders={"flag_type": FLAG_TYPES})
        fig.update_yaxes(automargin=True, title=None, tickfont=dict(size=12))
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_xaxes(range=[0, rule_counts["flags"].max() * 1.15])
        fig.update_layout(height=max(320, 40 * len(rule_counts) + 120))
        show_chart(fig)

# ---- Stage bottlenecks --------------------------------------------------------- #
with tab_bn:
    section("Stage bottlenecks", "Where requests spend their time between consecutive events.")
    st.markdown(f"Durations are measured between **consecutive events** and only when "
                f"**both timestamps exist**. Steps touching a missing timestamp are counted "
                f"as *incomplete*, never guessed. Unit: **{ulabel}**.")
    ok = steps_f[steps_f["duration_status"] == "OK"]
    if ok.empty:
        st.info("No step has two valid timestamps for the current filters.")
    else:
        stats = ok.groupby("bottleneck_group")[dcol].agg(
            steps="count", median="median", mean="mean",
            p90=lambda s: s.quantile(0.9), max="max").reset_index()
        tot = steps_f.groupby("bottleneck_group").agg(
            total_steps=("request_id", "size"),
            incomplete_steps=("duration_status", lambda s: int((s != "OK").sum()))).reset_index()
        stats = stats.merge(tot, on="bottleneck_group", how="right")
        stats["bottleneck_group"] = pd.Categorical(stats["bottleneck_group"], GROUP_ORDER, ordered=True)
        stats = stats.sort_values("bottleneck_group")

        fig = go.Figure()
        fig.add_bar(x=stats["bottleneck_group"], y=stats["median"], name="Median")
        fig.add_scatter(x=stats["bottleneck_group"], y=stats["mean"], mode="markers",
                        name="Mean", marker=dict(size=11, symbol="diamond", color="crimson"))
        fig.update_layout(title=f"Time spent per stage transition ({ulabel})",
                          yaxis_title=ulabel.capitalize(), xaxis_title=None)
        show_chart(fig)

        l, r = st.columns(2, gap="medium")
        with l:
            # Horizontal boxes with wrapped labels: long transition names stay fully readable
            box = ok.assign(group=ok["bottleneck_group"].map(lambda g: wrap_path(g, 22)))
            order = [wrap_path(g, 22) for g in GROUP_ORDER]  # listed top → bottom
            fig = px.box(box, y="group", x=dcol, orientation="h", points="outliers",
                         category_orders={"group": order}, hover_name="bottleneck_group",
                         title="Spread of durations", labels={dcol: ulabel.capitalize()})
            fig.update_yaxes(automargin=True, title=None, tickfont=dict(size=11))
            fig.update_layout(height=460)
            show_chart(fig)
        with r:
            # Which transition is the single slowest step of each request?
            okh = steps_f[steps_f["duration_status"] == "OK"]
            slowest = okh.loc[okh.groupby("request_id")["duration_hours"].idxmax()]
            share = slowest["bottleneck_group"].value_counts().reset_index()
            share.columns = ["group", "requests"]
            fig = px.pie(share, names="group", values="requests", hole=0.45,
                         title="Where each request loses the most time")
            fig.update_traces(texttemplate="%{percent:.0%}", textposition="outside",
                              automargin=True)
            fig.update_layout(height=460, legend=dict(font=dict(size=11)))
            show_chart(fig)

        section("Hot spots", "Median time per transition for each department or category.")
        dim = st.radio("Heatmap by", ["department", "category"], horizontal=True)
        heat = (ok.pivot_table(index=dim, columns="bottleneck_group", values=dcol, aggfunc="median")
                .reindex(columns=[g for g in GROUP_ORDER if g in set(ok["bottleneck_group"])]))
        fig = px.imshow(heat, text_auto=".1f", aspect="auto", color_continuous_scale="Plasma",
                        title=f"Median {ulabel} per transition by {dim}",
                        labels=dict(color=ulabel.capitalize(), x="", y=""))
        show_chart(fig)

        section("Transition statistics")
        table(stats.round(2).rename(columns={"bottleneck_group": "transition group"}))

# ---- Comparison ------------------------------------------------------------------ #
with tab_cmp:
    section("Department / Category comparison", "Turnaround, delay, rework and flag rates side by side.")
    by = st.radio("Compare by", ["department", "category"], horizontal=True)
    gs = group_summary(req, by)

    a, b = st.columns(2, gap="medium")
    with a:
        show_chart(bar(gs, by, "median_turnaround_days", "Median turnaround (days)", "Days"))
    with b:
        show_chart(bar(gs, by, "median_approval_delay_hours",
                       "Median approval delay (hours)", "Hours"))
    a, b = st.columns(2, gap="medium")
    with a:
        show_chart(bar(gs, by, "delay_rate",
                       f"Delay rate (approval > {sla_approval}h or total > {sla_total}d)",
                       "% of requests", percent=True))
    with b:
        show_chart(bar(gs, by, "reopen_rate", "Reopen rate", "% of requests", percent=True))

    # Share of requests carrying each flag type, per group
    section("Flags & distribution")
    if len(flags_f):
        uniq = flags_f.drop_duplicates(["request_id", "flag_type"])
        cnt = uniq.groupby([by, "flag_type"]).size().rename("n").reset_index()
        cnt = cnt.merge(gs[[by, "requests"]], on=by)
        cnt["% of requests"] = cnt["n"] / cnt["requests"] * 100
        fig = px.bar(cnt, x=by, y="% of requests", color="flag_type", barmode="group",
                     title="Share of requests with each flag type", color_discrete_map=FLAG_COLORS,
                     category_orders={"flag_type": FLAG_TYPES})
        show_chart(fig)

    tt = req.dropna(subset=["turnaround_days"])
    if len(tt):
        fig = px.box(tt, x=by, y="turnaround_days", points="all", color=by,
                     hover_data=["request_id"], title="Turnaround distribution (days)")
        fig.update_layout(showlegend=False)
        show_chart(fig)

    section("Summary table")
    show = gs.copy()
    for col in ["complete_rate", "delay_rate", "reopen_rate", "transition_flag_rate",
                "missing_ts_rate"]:
        show[col] = (show[col] * 100).round(1)
    table(show.round(2))

# ---- Flags ------------------------------------------------------------------------ #
with tab_flags:
    section("Transition flags", "Exact rule and reason for every detected anomaly.")
    st.markdown("Every flag lists the **exact rule and reason**. "
                "*Data quality* flags (missing timestamps) are shown separately from "
                "workflow-transition flags.")
    f1, f2 = st.columns(2, gap="medium")
    types = f1.multiselect("Flag type", FLAG_TYPES, default=FLAG_TYPES)
    rules = f2.multiselect("Rule", sorted(flags_f["rule"].unique()),
                           default=sorted(flags_f["rule"].unique()))
    ff = flags_f[flags_f["flag_type"].isin(types) & flags_f["rule"].isin(rules)]
    st.caption(f"{len(ff):,} flags on {ff['request_id'].nunique():,} requests")
    table(ff[["request_id", "department", "category", "seq", "event_id", "stage",
              "flag_type", "rule", "reason"]].sort_values(["request_id", "seq"]))
    st.download_button("Download flags (CSV)", ff.to_csv(index=False).encode(),
                       "transition_flags.csv", "text/csv")

# ---- Single request inspector -------------------------------------------------------- #
with tab_insp:
    options = sorted(req["request_id"])
    # Convenience: default to a request with a reopen loop so the feature is visible at once
    reopened = req.loc[req["has_reopen"], "request_id"].tolist()
    default_idx = options.index(reopened[0]) if reopened else 0
    rid = st.selectbox("Select request_id", options, index=default_idx)

    r = req[req["request_id"] == rid].iloc[0]
    ev = events_f[events_f["request_id"] == rid].sort_values("seq")
    stp = steps_f[steps_f["request_id"] == rid]
    fl = flags_f[flags_f["request_id"] == rid]

    section("Request summary")
    c = st.columns(6, gap="medium")
    c[0].metric("Department", r["department"])
    c[1].metric("Category", r["category"])
    c[2].metric("Status", "Completed" if r["is_complete"] else f"Open ({r['final_stage']})")
    c[3].metric("Turnaround", fmt(r["turnaround_days"], 1, " d"))
    c[4].metric("Reopen cycles", int(r["reopen_count"]))
    c[5].metric("Flags", int(r["n_flags"]))
    if r["start_basis"] != "Purchase Request":
        st.warning(f"Turnaround start uses: {r['start_basis']} (no valid Purchase Request timestamp).")

    # Reconstructed path
    section("Reconstructed path")
    st.markdown(f"`{r['path']}`")
    st.caption("⟲ = reopen · ⚠ = event has no valid timestamp")
    for cyc, cg in ev.groupby("cycle"):
        nodes = " → ".join(node_label(x.stage, x.is_reopen, pd.isna(x.event_timestamp))
                           for x in cg.itertuples())
        st.markdown(f"**Cycle {cyc}:** {nodes}")

    # Chronological events table
    section("Chronological events")
    flag_by_event = fl.groupby("event_id")["rule"].apply(lambda s: "; ".join(s))
    ev_view = pd.DataFrame({
        "seq": ev["seq"], "cycle": ev["cycle"], "event_id": ev["event_id"],
        "stage": ev["stage"], "status": ev["status"],
        "timestamp": ev["event_timestamp"].dt.strftime("%Y-%m-%d %H:%M").fillna("⚠ missing"),
        "remarks": ev["remarks"],
        "flags": ev["event_id"].map(flag_by_event).fillna(""),
    })
    table(ev_view)

    # Cycle breakdown
    section("Cycle breakdown")
    cyc_rows = []
    n_cyc = int(ev["cycle"].max())
    for cyc, cg in ev.groupby("cycle"):
        t = cg["event_timestamp"].dropna()
        dur = (t.max() - t.min()).total_seconds() / 3600 if len(t) > 1 else np.nan
        last_ev = cg.iloc[-1]
        if cyc < n_cyc or last_ev["is_reopen"]:
            outcome = f"Reopened at {last_ev['stage']}" if last_ev["stage"] != REOPEN else "Reopened"
        else:
            outcome = "Completed (Invoice)" if r["is_complete"] else f"Open at {r['final_stage']}"
        cyc_rows.append({
            "cycle": cyc, "events": len(cg),
            "stages": " → ".join(cg["stage"]),
            "first_valid_ts": t.min(), "last_valid_ts": t.max(),
            "duration_hours": round(dur, 1) if pd.notna(dur) else np.nan,
            "duration_days": round(dur / 24, 2) if pd.notna(dur) else np.nan,
            "missing_timestamps": int(cg["event_timestamp"].isna().sum()),
            "outcome": outcome,
        })
    table(pd.DataFrame(cyc_rows))

    # Stage durations
    section("Stage-to-stage durations")
    if stp.empty:
        st.info("Only one event - no transitions to measure.")
    else:
        sv = stp[["cycle", "from_seq", "to_seq", "transition", "step_type",
                  "start_ts", "end_ts", "duration_hours", "duration_days", "duration_status"]].copy()
        sv["duration_hours"] = sv["duration_hours"].round(1)
        sv["duration_days"] = sv["duration_days"].round(2)
        table(sv)
        bad = (stp["duration_status"] != "OK").sum()
        if bad:
            st.warning(f"{bad} step(s) have no duration because of missing timestamps "
                       "- they are flagged, not estimated.")
        timed = stp[stp["duration_status"] == "OK"].copy()
        if len(timed):
            timed["end_plot"] = timed["end_ts"].where(timed["end_ts"] > timed["start_ts"],
                                                      timed["start_ts"] + pd.Timedelta(minutes=30))
            timed["Cycle"] = "Cycle " + timed["cycle"].astype(str)
            fig = px.timeline(timed, x_start="start_ts", x_end="end_plot", y="Cycle",
                              color="transition", hover_data=["duration_hours", "step_type"],
                              title="Timeline of measurable steps")
            fig.update_yaxes(autorange="reversed")
            show_chart(fig)

    # Transition flags
    section("Transition flags")
    if fl.empty:
        st.success("No flags - clean path with complete timestamps.")
    else:
        table(fl[["seq", "event_id", "stage", "flag_type", "rule", "reason"]]
              .sort_values("seq"))

# ---- Data -------------------------------------------------------------------------------- #
with tab_data:
    section("Reconstructed path per request")
    cols = ["request_id", "department", "category", "path", "n_events", "reopen_count",
            "final_stage", "is_complete", "turnaround_days", "approval_delay_hours",
            "missing_ts_events", "n_flags", "flag_rules"]
    out = req[cols].copy()
    out["turnaround_days"] = out["turnaround_days"].round(2)
    out["approval_delay_hours"] = out["approval_delay_hours"].round(1)
    table(out)
    st.download_button("Download request summary (CSV)", out.to_csv(index=False).encode(),
                       "request_summary.csv", "text/csv")
    with st.expander("Parsed event log (chronological per request)"):
        table(events_f[["request_id", "seq", "cycle", "event_id", "department", "category",
                        "stage", "status", "event_timestamp", "ts_raw", "remarks"]])