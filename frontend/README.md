# PulmoAI - Chest X-Ray Decision Support Frontend

Vite + React single-page frontend application designed for the **DenseNet121** model backend with **Groq AI** clinical report summarization.

---

## 🩺 Key Features

- **Modern Medical Radiology Aesthetic**: Dark obsidian theme, glassmorphic panels, and animated feedback meters.
- **Drag-and-Drop Image Uploader**: Accepts chest radiograph images (`.png`, `.jpg`, `.jpeg`).
- **Interactive Radiology Viewport**:
  - Image preview with real-time **Color Invert** and **Contrast Enhancement** tools.
- **Patient Context Integration**:
  - Optional clinical symptom / history notes passed directly to Groq AI for customized clinical reports.
- **Dynamic Diagnostic Results**:
  - Primary Diagnostic Verdict badge (`NORMAL`, `PNEUMONIA`, `TURBERCULOSIS`).
  - Animated Differential Probability Distribution bars.
- **Groq AI Clinical Radiology Report Card**:
  - Clinical Overview, Findings & Radiological Context, Recommended Next Steps, and Differential Considerations.
  - Interactive "Regenerate" button to update the clinical report when new patient notes are added.
- **Real-Time Backend Status**:
  - Live indicator pills showing DenseNet121 and Groq LLM connectivity.

---

## 🚀 Running the Frontend

### 1. Install Dependencies
```bash
cd frontend
npm install
```

### 2. Start Vite Dev Server
```bash
npm run dev
```

The app will start on [http://localhost:5173](http://localhost:5173).

All API requests (`/health`, `/predict`, `/summarize`) are automatically proxied to the backend at `http://127.0.0.1:8000`.

### 3. Production Build
```bash
npm run build
```
Build output is saved to `frontend/dist/`.
