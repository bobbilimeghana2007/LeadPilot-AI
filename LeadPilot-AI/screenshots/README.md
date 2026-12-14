# LeadPilot AI — Application Screenshots Checklist

To capture genuine screenshots of the running application for your SVC BUILDATHON 2026 submission:

1. Start the application locally:
   ```bash
   python app.py
   ```
2. Open `http://127.0.0.1:5000` in your browser and capture:
   - `01_login.png` — Login / Registration screen
   - `02_dashboard.png` — Executive Dashboard (after importing 10 UCI sample leads or adding leads)
   - `03_leads.png` — Lead Management table with search/filter
   - `04_predict.png` — AI Lead Scoring result with probability, segment, and follow-up assistant
   - `05_segmentation.png` — K-Means Customer Segmentation charts & cluster cards
   - `06_analytics.png` — Random Forest evaluation metrics, ROC curve, confusion matrix, and permutation importance
   - `07_marketing.png` — Marketing Content Assistant & TF-IDF template matches
3. Save captured PNG files into this `screenshots/` folder and re-run `python docs/generate_docs.py` to embed them automatically into `docs/project_documentation.docx`.
