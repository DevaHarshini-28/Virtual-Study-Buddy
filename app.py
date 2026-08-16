import os
import uuid
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

TASKS_PATH = os.path.join(DATA_DIR, "tasks.csv")
SCORES_PATH = os.path.join(DATA_DIR, "scores.csv")

DEFAULT_SUBJECTS = ["Math","Physics","Chemistry","CS","English","Data Structures","OOPs with Java","DBMS","CNS","DCCN","OS","Cloud Computing"]

# ----------------- Helpers -----------------
def load_csv(path, cols):
    if os.path.exists(path):
        df = pd.read_csv(path)
        for c in cols:
            if c not in df.columns:
                df[c] = None
        return df[cols]
    else:
        return pd.DataFrame(columns=cols)

def save_csv(path, df):
    df.to_csv(path, index=False)

def ensure_dataframes():
    tasks = load_csv(TASKS_PATH, ["id","date","subject","topic","due_date","est_hours","difficulty","status","done_hours"])
    scores = load_csv(SCORES_PATH, ["date","subject","hours_studied","score"])
    # type conversions
    for c in ["date","due_date"]:
        if c in tasks.columns:
            tasks[c] = pd.to_datetime(tasks[c], errors="coerce")
    if "date" in scores.columns:
        scores["date"] = pd.to_datetime(scores["date"], errors="coerce")
    tasks["est_hours"] = pd.to_numeric(tasks["est_hours"], errors="coerce")
    tasks["difficulty"] = pd.to_numeric(tasks["difficulty"], errors="coerce")
    tasks["done_hours"] = pd.to_numeric(tasks["done_hours"], errors="coerce")
    scores["hours_studied"] = pd.to_numeric(scores["hours_studied"], errors="coerce")
    scores["score"] = pd.to_numeric(scores["score"], errors="coerce")
    tasks["status"] = tasks["status"].fillna("planned")
    return tasks, scores

def add_task(tasks, date, subject, topic, due_date, est_hours, difficulty):
    row = {
        "id": str(uuid.uuid4())[:8],
        "date": pd.to_datetime(date),
        "subject": subject,
        "topic": topic,
        "due_date": pd.to_datetime(due_date),
        "est_hours": float(est_hours),
        "difficulty": int(difficulty),
        "status": "planned",
        "done_hours": 0.0,
    }
    return pd.concat([tasks, pd.DataFrame([row])], ignore_index=True)

def mark_progress(tasks, row_id, added_hours, new_status):
    tasks.loc[tasks["id"] == row_id, "done_hours"] = (
        tasks.loc[tasks["id"] == row_id, "done_hours"].fillna(0) + float(added_hours)
    ).values
    tasks.loc[tasks["id"] == row_id, "status"] = new_status
    return tasks

def add_score(scores, date, subject, hours, score):
    row = {
        "date": pd.to_datetime(date),
        "subject": subject,
        "hours_studied": float(hours),
        "score": float(score)
    }
    return pd.concat([scores, pd.DataFrame([row])], ignore_index=True)

def plan_recommendations(tasks, start_date, end_date, daily_hours=3.0):
    # Heuristic: priority = difficulty * urgency_factor * remaining_hours
    df = tasks.copy()
    df = df[df["status"].isin(["planned","in_progress"])].copy()
    if df.empty:
        return pd.DataFrame(columns=["subject","recommended_hours"])
    df["remaining_hours"] = (df["est_hours"].fillna(0) - df["done_hours"].fillna(0)).clip(lower=0)
    horizon_days = (pd.to_datetime(end_date) - pd.to_datetime(start_date)).days + 1
    df["days_to_due"] = (pd.to_datetime(df["due_date"]) - pd.to_datetime(start_date)).dt.days.clip(lower=0)
    df["urgency"] = (1.0 / (1 + df["days_to_due"]))  # nearer due date => higher urgency
    df["priority"] = df["difficulty"].fillna(1) * df["urgency"] * df["remaining_hours"]
    # allocate hours across subjects proportionally to priority
    per_day_total = daily_hours
    total_hours = per_day_total * horizon_days
    if df["priority"].sum() <= 0:
        return pd.DataFrame(columns=["subject","recommended_hours"])
    subj_priority = df.groupby("subject")["priority"].sum()
    alloc = (subj_priority / subj_priority.sum()) * total_hours
    rec = alloc.reset_index()
    rec.columns = ["subject","recommended_hours"]
    return rec.sort_values("recommended_hours", ascending=False)

def tips_engine(tasks, scores):
    tips = []
    # fatigue risk: many planned hours with declining scores
    recent = scores.sort_values("date").groupby("subject").tail(3)
    for sub, grp in recent.groupby("subject"):
        if len(grp) >= 3:
            s = grp["score"].values
            if s[2] < s[1] < s[0]:
                tips.append(f"Scores in {sub} are trending down. Consider shorter sessions + spaced repetition.")
    # focus: subjects with near due tasks and low progress
    upcoming = tasks[(tasks["status"].isin(["planned","in_progress"])) & (tasks["due_date"] <= pd.Timestamp.today() + pd.Timedelta(days=3))]
    for sub, grp in upcoming.groupby("subject"):
        rem = (grp["est_hours"] - grp["done_hours"]).clip(lower=0).sum()
        if rem > 0:
            tips.append(f"{sub} has urgent tasks due soon. Allocate ~{rem:.1f} hrs this week.")
    # balance: if one subject consumes >60% hours
    totals = tasks.groupby("subject")["done_hours"].sum()
    if not totals.empty:
        top_subj = totals.idxmax()
        if totals.max() > totals.sum() * 0.6 and len(totals) > 1:
            tips.append(f"You're spending most time on {top_subj}. Ensure balance to avoid neglecting other subjects.")
    if not tips:
        tips.append("Great momentum! Keep sessions focused (45–60 mins) and end with a quick recall quiz.")
    return tips

def train_predict_next(scores, subject):
    """
    Train simple regression on date index + hours to predict next score.
    Returns model, MAE, predicted next score, and the date for the prediction.
    """
    df = scores[scores["subject"] == subject].dropna()
    if len(df) < 3:
        return None, None, None, None
    df = df.sort_values("date")
    df["t"] = (df["date"] - df["date"].min()).dt.days
    X = df[["t","hours_studied"]].values
    y = df["score"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
    mdl = LinearRegression()
    mdl.fit(X_tr, y_tr)
    pred_te = mdl.predict(X_te)
    mae = mean_absolute_error(y_te, pred_te)
    # next instance prediction: next day with avg hours (1 week ahead)
    next_t = df["t"].max() + 7
    next_date = df["date"].max() + pd.Timedelta(days=7)
    avg_h = max(1.0, float(df["hours_studied"].tail(5).mean()))
    next_pred = mdl.predict(np.array([[next_t, avg_h]]))[0]
    # Clip prediction to the valid score range 0–100
    next_pred = float(np.clip(next_pred, 0, 100))
    return mdl, mae, next_pred, next_date

# ----------------- UI -----------------
st.set_page_config(page_title="StudySpark — Virtual Study Buddy", page_icon="📚", layout="wide")
st.title("📚 StudySpark — Virtual Study Buddy (Offline)")
st.caption("Plan your study week, track scores, get smart suggestions, and forecast performance — all offline.")

tasks, scores = ensure_dataframes()

tab_plan, tab_scores, tab_suggest, tab_analytics, tab_io = st.tabs(
    ["Planner","Scores & ML","Suggestions","Analytics","Import/Export"]
)

# -------- Planner --------
with tab_plan:
    st.subheader("Add Task")
    c1, c2, c3 = st.columns(3)
    with c1:
        date = st.date_input("Plan date", value=pd.Timestamp.today())
        subject = st.selectbox("Subject", DEFAULT_SUBJECTS)
    with c2:
        topic = st.text_input("Topic", value="")
        due = st.date_input("Due date", value=pd.Timestamp.today() + pd.Timedelta(days=3))
    with c3:
        est = st.number_input("Estimated hours", min_value=0.5, max_value=20.0, value=2.0, step=0.5)
        diff = st.slider("Difficulty (1=easiest, 5=hardest)", 1, 5, 3)
    if st.button("Add task"):
        tasks = add_task(tasks, date, subject, topic, due, est, diff)
        save_csv(TASKS_PATH, tasks)
        st.success("Task added.")

    st.subheader("Your Tasks")
    display_tasks = tasks.sort_values(["due_date","subject"]).copy()
    # show date only (no time) for display
    for col in ["date", "due_date"]:
        if col in display_tasks.columns:
            display_tasks[col] = pd.to_datetime(display_tasks[col], errors="coerce").dt.date
    st.dataframe(display_tasks.reset_index(drop=True), use_container_width=True, height=300)

    st.subheader("Update Progress")
    sel = st.selectbox("Select task ID", tasks["id"].tolist() if not tasks.empty else [])
    prog_col1, prog_col2, prog_col3 = st.columns(3)
    with prog_col1:
        addh = st.number_input("Add done hours", min_value=0.0, max_value=20.0, value=1.0, step=0.5)
    with prog_col2:
        new_status = st.selectbox("New status", ["planned","in_progress","done"], index=1)
    with prog_col3:
        if st.button("Save progress"):
            if sel:
                tasks = mark_progress(tasks, sel, addh, new_status)
                save_csv(TASKS_PATH, tasks)
                st.success("Progress updated.")

# -------- Scores & ML --------
with tab_scores:
    st.subheader("Add Score Entry")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        sdate = st.date_input("Assessment date", value=pd.Timestamp.today())
    with s2:
        ssub = st.selectbox("Subject", DEFAULT_SUBJECTS, key="ssub")
    with s3:
        shours = st.number_input("Hours studied before test", min_value=0.0, max_value=50.0, value=3.0, step=0.5)
    with s4:
        sscore = st.number_input("Score (0–100)", min_value=0.0, max_value=100.0, value=70.0, step=1.0)
    if st.button("Add score"):
        scores = add_score(scores, sdate, ssub, shours, sscore)
        save_csv(SCORES_PATH, scores)
        st.success("Score added.")

    st.subheader("Scores Table")
    display_scores = scores.sort_values(["subject","date"]).copy()
    if not display_scores.empty:
        display_scores["date"] = pd.to_datetime(display_scores["date"], errors="coerce").dt.date
    st.dataframe(display_scores.reset_index(drop=True), use_container_width=True, height=300)

    st.subheader("Train Predictor (per subject)")
    mdl_sub = st.selectbox("Subject to model", DEFAULT_SUBJECTS, key="mdlsub")
    mdl, mae, next_pred, next_date = train_predict_next(scores, mdl_sub)
    if mdl is None:
        st.info("Need at least 3 entries for this subject to train a model.")
    else:
        st.success(f"Model trained. MAE ≈ {mae:.2f}. Predicted next score (≈1 week ahead): {next_pred:.1f}")
        # Plot trend
        df = scores[scores["subject"]==mdl_sub].copy()
        df = df.dropna(subset=["date","score"]).sort_values("date")
        if not df.empty:
            fig, ax = plt.subplots()

            # actual scores
            ax.plot(df["date"], df["score"], marker="o", label="Actual scores")

            # predicted point (clip to stay inside the 0–100 range visually)
            last_date = df["date"].max()
            last_score = df["score"].iloc[-1]
            pred_for_plot = min(max(next_pred, 0), 99)  # keep a bit below the top
            ax.plot(
                [last_date, next_date],
                [last_score, pred_for_plot],
                linestyle="--",
                marker="x",
                label="Predicted next score"
            )

            ax.set_title(f"{mdl_sub} — Score Trend")
            ax.set_xlabel("Date")
            ax.set_ylabel("Score (0–100)")
            ax.set_ylim(0, 100)

            # nicer date formatting & rotation
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            fig.autofmt_xdate(rotation=45)

            ax.legend()
            st.pyplot(fig)

# -------- Suggestions --------
with tab_suggest:
    st.subheader("Smart Weekly Schedule")
    start = st.date_input("Start date", value=pd.Timestamp.today())
    end = st.date_input("End date", value=pd.Timestamp.today() + pd.Timedelta(days=6))
    daily_hours = st.number_input("Target study hours per day", min_value=1.0, max_value=12.0, value=3.0, step=0.5)
    rec = plan_recommendations(tasks, start, end, daily_hours)
    if rec.empty:
        st.info("No pending tasks to schedule.")
    else:
        st.dataframe(rec.reset_index(drop=True), use_container_width=True)
        # Simple bar chart for allocation
        fig, ax = plt.subplots()
        ax.bar(rec["subject"], rec["recommended_hours"])
        ax.set_title("Recommended Hours Allocation (Weekly)")
        ax.set_xlabel("Subject")
        ax.set_ylabel("Hours")
        st.pyplot(fig)

    st.subheader("AI-style Tips")
    tips = tips_engine(tasks, scores)
    for t in tips:
        st.write("- " + t)

# -------- Analytics --------
with tab_analytics:
    st.subheader("Time Utilization by Subject")
    util = tasks.groupby("subject")["done_hours"].sum().sort_values(ascending=False)
    if not util.empty:
        fig, ax = plt.subplots()
        ax.bar(util.index, util.values)
        ax.set_title("Total Done Hours by Subject")
        ax.set_xlabel("Subject")
        ax.set_ylabel("Hours")
        st.pyplot(fig)
    else:
        st.info("No progress logged yet.")

    st.subheader("Scores by Subject (latest)")
    latest = scores.sort_values("date").groupby("subject").tail(1)
    if not latest.empty:
        fig, ax = plt.subplots()
        ax.bar(latest["subject"], latest["score"])
        ax.set_title("Latest Scores by Subject")
        ax.set_xlabel("Subject")
        ax.set_ylabel("Score")
        st.pyplot(fig)

# -------- Import/Export --------
with tab_io:
    st.subheader("Export")
    # Direct download buttons (no extra click)
    st.download_button(
        "Download tasks.csv",
        load_csv(TASKS_PATH, ["id","date","subject","topic","due_date","est_hours","difficulty","status","done_hours"]).to_csv(index=False).encode("utf-8"),
        "tasks.csv",
        "text/csv"
    )
    st.download_button(
        "Download scores.csv",
        load_csv(SCORES_PATH, ["date","subject","hours_studied","score"]).to_csv(index=False).encode("utf-8"),
        "scores.csv",
        "text/csv"
    )

    st.subheader("Import (will overwrite)")
    up_tasks = st.file_uploader("Upload tasks.csv", type=["csv"], key="up_tasks")
    if up_tasks is not None:
        try:
            df_new = pd.read_csv(up_tasks)
            save_csv(TASKS_PATH, df_new)
            st.success("Imported tasks.csv")
        except Exception as e:
            st.error(f"Failed to import tasks: {e}")
    up_scores = st.file_uploader("Upload scores.csv", type=["csv"], key="up_scores")
    if up_scores is not None:
        try:
            df_new = pd.read_csv(up_scores)
            save_csv(SCORES_PATH, df_new)
            st.success("Imported scores.csv")
        except Exception as e:
            st.error(f"Failed to import scores: {e}")
