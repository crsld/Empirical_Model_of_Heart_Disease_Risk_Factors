# Heart disease model: backend and frontend

```
webapp/
  backend/app.py                 Flask API (reuses heart_disease_model.py)
  backend/heart_disease_model.py the same program as the Colab notebook
  data/CDCHeartRisk.xlsx         the official dataset
  results/                       CSV tables and PNG figures from the Colab run (results.zip)
  frontend/index.html, style.css, app.js
  requirements.txt
```

Run (from the webapp folder):

    python -m venv .venv
    .venv\Scripts\activate          (Windows)   or   source .venv/bin/activate  (macOS/Linux)
    pip install -r requirements.txt
    python backend/app.py

Open http://127.0.0.1:5000

API: GET /api/health, /api/model, /api/states, /api/results/<table>, /figures/<png>; POST /api/calculate (mode: policy, predict, gap, scenario).

To refresh the results after a new Colab run: replace the files in results/ with the ones from results.zip.
