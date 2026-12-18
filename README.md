# CreditShield AI — Bad Debt Risk Screening Web App

React (light-themed curved glassmorphism UI) + Python FastAPI backend serving **`Tuned LGBM (Top 50, Sigmoid Cal)`**.

## Features
- **Customer ID Risk Screening:** Look up any Customer ID from the active dataset (defaults to `13,774` unseen test customers in `models/customers.csv.gz`).
- **Dataset Upload (`.csv`, `.csv.gz`, `.xlsx`, `.xlsm`):** Upload prebuilt 50-feature files, raw credit/bureau datasets, or Customer ID lists—then screen any uploaded Customer ID or download the full scored CSV report.
- **Calibrated Risk & Policy Tiers:** Displays calibrated Default Risk % (`16.78%` operating cutoff), Confidence %, 3-tier decision band (`Low < 10%`, `Review 10–20%`, `High >= 20%`), and decoded applicant risk signals.

## Run Locally

### Option 1: Single Command (Serves Built React UI + FastAPI on Port 8000)
```powershell
cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```
Open: `http://127.0.0.1:8000`

### Option 2: Frontend Dev Mode (Hot Reload)
Terminal 1 (Backend):
```powershell
cd backend
python -m uvicorn main:app --reload --port 8000
```
Terminal 2 (React Frontend):
```powershell
cd frontend
npm run dev
```
Open: `http://localhost:5173`

## Docker Deployment (Railway / Render / Cloud Run)
```bash
docker build -t bad-debt-app .
docker run -p 8000:8000 -e THRESHOLD=0.167829 bad-debt-app
```
