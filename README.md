# 📦 Procurement Approval Delay Analysis

Streamlit dashboard that reconstructs procurement approval paths (Purchase Request → Approval →
Purchase Order → Receipt → Invoice), tracks reopen cycles, measures stage delays and flags
missing / out-of-sequence transitions. No external APIs.

## Project layout
```
app.py                 # Streamlit dashboard
generate_data.py       # synthetic log generator (3 profiles)
requirements.txt
.streamlit/config.toml # dark theme
data/
  procurement_logs.csv # Baseline Messy Logs
  high_reopen_logs.csv # High-Delay & Reopen Heavy
  clean_logs.csv       # Clean Low-Issue Logs
```
If a preset CSV is missing, the app regenerates it automatically on startup.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Regenerate the datasets any time with `python generate_data.py` (or `--profile high_reopen`).

## Push to GitHub
```bash
git init
git add .
git commit -m "Procurement approval delay analysis"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```
(Create the empty repository on github.com first. Keep `data/` and `.streamlit/` in the repo.)

## Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Choose your repository, branch `main`, and set **Main file path** to `app.py`.
4. (Optional) **Advanced settings** → pick Python 3.11 or newer.
5. Click **Deploy**. Later `git push` commits redeploy the app automatically.

## Using your own CSV
Pick **Custom CSV upload** in the sidebar. Required columns:
`event_id, request_id, department, category, stage, event_timestamp, status, remarks`.
A template can be downloaded from the sidebar.
