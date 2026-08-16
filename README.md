# Virtual Study Buddy with AI (Daily Planner + ML Performance Tracker)

Offline Streamlit app for planning study tasks, tracking scores, predicting upcoming performance, and getting personalized tips.

## Quick Start
```bash
python -m venv .venv
#source .venv/bin/activate 
Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Tabs
- **Planner**: Add/edit tasks with subject, topic, due date, estimated hours, difficulty, status.
- **Scores & ML**: Enter past scores/hours; train per-subject regression to predict next score.
- **Suggestions**: Smart schedule recommendations and AI-style tips.
- **Analytics**: Subject-wise trends and utilization charts.
- **Import/Export**: Save or load CSVs for tasks and scores.
