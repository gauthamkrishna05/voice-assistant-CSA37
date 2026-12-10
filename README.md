# VoiceTest — Testing of a Voice Assistant and Speech-Enabled Application

**Tagline:** *"Test Every Voice. Validate Every Response."*

A full-stack academic final-year software testing platform built with React, Vite, Tailwind CSS, Recharts, Node.js/Express, SQLite (`node:sqlite`), and the browser Web Speech API (`SpeechRecognition` & `SpeechSynthesis`).

---

## Project Structure

```text
voicetest/
├── backend/
│   ├── data/                   # Persistent SQLite database (voicetest.db)
│   ├── src/
│   │   ├── db/
│   │   │   ├── database.js     # SQLite connection (node:sqlite)
│   │   │   └── init.js         # 9-table schema + 24 seeded test cases
│   │   ├── engines/
│   │   │   ├── werEngine.js    # Word Error Rate & edit-distance alignment
│   │   │   ├── intentEngine.js # Intent classifier & dialogue evaluator
│   │   │   └── testRunner.js   # Automated test execution engine
│   │   ├── middleware/
│   │   │   └── auth.js         # JWT session verification
│   │   ├── routes/             # Auth, TestCases, Modules, Executions, Analytics, Reports
│   │   └── server.js           # Express server + static frontend serving
│   ├── .env.example
│   └── package.json
├── frontend/
│   ├── src/
│   │   ├── api/client.js       # Fetch client + report download helper
│   │   ├── components/         # Layout, ProtectedRoute, StatusBadge
│   │   ├── context/            # AuthContext, ToastContext
│   │   ├── hooks/              # useSpeechRecognition (STT, TTS, Audio RMS meter)
│   │   └── pages/              # All 15 application pages (lazy-loaded)
│   ├── .env.example
│   ├── vite.config.js
│   └── package.json
├── Dockerfile
├── render.yaml
├── package.json
└── README.md
```

---

## Running Locally (Development)

### 1. Install Dependencies & Initialize SQLite
```bash
npm run install:all
npm run init-db
```

### 2. Start Backend (`http://localhost:5000`) & Frontend (`http://localhost:5173`)
```bash
# Terminal 1
cd backend
npm start

# Terminal 2
cd frontend
npm run dev
```

---

## Production Build (Single-Server Mode)

Express automatically serves `frontend/dist` when built:
```bash
npm run build
npm start
```
Then open `http://localhost:5000`.

---

## Cloud Deployment Options

> **Important for Microphone / Web Speech API:** Browsers only allow `getUserMedia()` and `SpeechRecognition` on `localhost` or **HTTPS** origins. All three cloud options below provide HTTPS automatically.

### Option 1: Deploy to Render (Recommended — Includes `render.yaml`)
1. Push this `voicetest` folder to a GitHub repository.
2. In Render, click **New + → Blueprint** (or **Web Service**) and connect the repository.
3. Render automatically reads `render.yaml` (`buildCommand: npm run build`, `startCommand: npm start`, Node 24+).
4. *(Optional for persistent SQLite across restarts on paid plans)* Mount a Render Disk at `/opt/render/project/src/backend/data`.

### Option 2: Deploy with Docker (Railway / Fly.io / VPS)
```bash
docker build -t voicetest-platform .
docker run -d -p 5000:5000 -e JWT_SECRET="your-secret" -v voicetest_data:/app/backend/data voicetest-platform
```

### Option 3: Split Deployment (Frontend on Vercel/Netlify + Backend on Render)
1. Deploy `backend/` on Render/Railway (`npm install && npm start`), setting `CORS_ORIGIN=https://your-frontend.vercel.app` and `JWT_SECRET`.
2. Deploy `frontend/` on Vercel/Netlify (`npm run build`, output directory `dist`), setting environment variable `VITE_API_URL=https://your-backend.onrender.com/api`.

---

## Streamlit Deployment (Python / Streamlit Community Cloud)

A full Python/Streamlit version of the VoiceTest platform is included at the repository root (`streamlit_app.py`) sharing the same SQLite schema (`backend/data/voicetest.db`), WER & Intent engines, automated test runner, and PDF/CSV/XLSX report exports.

### Run Streamlit Locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Deploy on Streamlit Community Cloud (`share.streamlit.io`)
1. Push this repository to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `streamlit_app.py`.
4. Streamlit Cloud automatically installs `requirements.txt` and applies `.streamlit/config.toml`.
