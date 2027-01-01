# ResolveIQ — IT Service Desk Resolution Prediction

ResolveIQ is an applied machine-learning project that explores whether information available when an IT support ticket is created can help estimate its resolution time and identify tickets at risk of extended resolution.

It contains two prediction tasks:

1. **Regression:** estimate elapsed time from ticket creation to resolution, in hours.
2. **Classification:** estimate the probability that a ticket's resolution time will exceed a training-derived threshold.

The classification target is an extended-resolution indicator, **not an official SLA breach**. The dataset does not provide a confirmed SLA definition for this project.

## Live cloud deployment

- **Render service:** https://resolveiq-api-b1lp.onrender.com
- **Health check:** https://resolveiq-api-b1lp.onrender.com/health
- **Interactive API documentation:** https://resolveiq-api-b1lp.onrender.com/docs
- **Prediction endpoint:** `POST https://resolveiq-api-b1lp.onrender.com/predict`

The service was deployed to Render from the GitHub repository using the Dockerfile. The health endpoint returned HTTP 200 with `models_loaded: true`, and the prediction endpoint returned HTTP 200.

> The free Render instance may spin down after inactivity. The first request after a period of inactivity can take longer while the service starts.

## Project structure

```text
Capstone 1/
├── ResolveIQ_Final_Notebook.ipynb
├── train.py
├── predict.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── README.md
├── artifacts/
│   ├── regression_model.joblib
│   ├── classification_model.joblib
│   └── metadata.json
├── deployment_evidence/
│   ├── 01_cloud_health_check.webp
│   ├── 02_cloud_prediction_response.webp
│   ├── 03_swagger_predict_test.webp
│   └── 04_render_live_deployment.webp
└── Help Desk Tickets/
    └── issues.csv
```

The raw dataset is not required to run the prediction API. It is required only to reproduce model training.

## Dataset

The project uses the **Mendeley Help Desk Tickets dataset, version 3**:

https://data.mendeley.com/datasets/btm76zndnt/3

Download the dataset and place `issues.csv` in:

```text
Help Desk Tickets/issues.csv
```

The notebook also inspects the dataset's supporting files where available. The project uses resolved support tickets of types `Ticket`, `Service` and `HD Service`, within the selected 2019–2023 modelling period.

## Modelling approach

- Resolution time is calculated from `issue_created` to `issue_resolution_date`, in hours.
- The modelling split is chronological: 2019–2021 training, 2022 validation and 2023 final test.
- The extended-resolution label threshold is the 75th percentile of training resolution time: approximately **625.53 hours**.
- The classification probability threshold selected on validation data is **0.40**.
- Predictors are restricted to information available at ticket creation. Post-resolution fields and workflow measurements are excluded to reduce target leakage.
- The selected regression pipeline uses project-aware Linear Regression with a log-transformed target.
- The selected classification pipeline uses project-aware, class-weighted Logistic Regression.

### Final test limitations

The 2023 test period exhibits substantial temporal distribution shift. The classification model achieved high recall but very low precision on the test set, and the regression model did not demonstrate a meaningful improvement over the median baseline across all error measures. These models should therefore be treated as experimental decision-support tools, not autonomous ticket-routing or SLA decisions.

## Environment setup

Python 3.11 is recommended.

From the project directory, create and activate a virtual environment if desired, then install dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

## Reproduce model training

Ensure the dataset is located at `Help Desk Tickets/issues.csv`, then run:

```bash
python train.py --data "Help Desk Tickets/issues.csv" --output artifacts
```

The script saves:

- `artifacts/regression_model.joblib`
- `artifacts/classification_model.joblib`
- `artifacts/metadata.json`

The training script reserves the 2023 records for final testing and does not use them to fit the models.

## Run the API locally without Docker

From the project directory:

```bash
python -m uvicorn predict:app --reload
```

Open:

- http://127.0.0.1:8000/health
- http://127.0.0.1:8000/docs

## Run locally with Docker

Build the image:

```bash
docker build -t resolveiq-api:1.0 .
```

Run the container:

```bash
docker run -d --name resolveiq-container -p 8000:8000 resolveiq-api:1.0
```

Test the health endpoint:

```text
http://127.0.0.1:8000/health
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Stop and remove the container when finished:

```bash
docker stop resolveiq-container
docker rm resolveiq-container
```

The Dockerfile defaults to port `8000` locally and uses the `PORT` environment variable when a hosting platform supplies one.

## API usage

The API exposes:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Reports whether both model artefacts loaded |
| POST | `/predict` | Returns regression and classification predictions |
| GET | `/docs` | Interactive Swagger documentation |

Example request body:

```json
{
  "issue_type": "Ticket",
  "issue_priority": "High",
  "issue_proj": "PROJECT-EXAMPLE",
  "created_month": 12,
  "created_day_of_week": 2,
  "created_hour": 9,
  "created_is_weekend": 0
}
```

Example response (illustrative):

```json
{
  "predicted_resolution_hours": 122.28,
  "extended_resolution_probability": 0.3994,
  "extended_resolution_risk": "Not high",
  "classification_probability_threshold": 0.4,
  "extended_resolution_definition_hours": 625.53,
  "warning": "Experimental decision support only. The extended-resolution threshold is derived from training data, not an official SLA. Review predictions before taking action."
}
```

The numeric values above are an example from a tested request, not a fixed response for every input.

## Deploy to Render using Docker

1. Push the project folder to a GitHub repository. Ensure the repository contains `Dockerfile`, `predict.py`, `requirements.txt` and the `artifacts/` directory.
2. The two `.joblib` model files must be included in Git. If `.gitignore` excludes `artifacts/*.joblib`, explicitly add the model files with `git add -f artifacts/regression_model.joblib artifacts/classification_model.joblib` from the project directory (adjust the paths if running from the repository root).
3. Sign in to https://dashboard.render.com/ and choose **New → Web Service**.
4. Connect the GitHub repository and select the `main` branch.
5. Select **Docker** as the runtime.
6. Configure the service:
   - Name: `resolveiq-api`
   - Root Directory: `Homework/Capstone 1` when the repository root is `ML_ZOOMCAMP_2026` and the project is in that subdirectory. If the project folder itself is the repository root, leave Root Directory blank.
   - Docker Build Context: `.`
   - Dockerfile Path: `Dockerfile`
   - Health Check Path: `/health`
   - Instance type: Free for a course demonstration
7. Leave the Docker Command and Pre-Deploy Command empty so Render uses the Dockerfile's `CMD`.
8. Create the web service and wait for the deployment to finish.
9. Open the generated public URL and verify `/health` and `/docs`.
10. In `/docs`, expand `POST /predict`, choose **Try it out**, submit the example JSON request above and confirm a successful response.

The Dockerfile starts Uvicorn on `0.0.0.0` and uses `${PORT:-8000}`. This means local Docker uses port 8000 by default, while Render can supply its own port at runtime. Do not hardcode a separate cloud port into the application command.

## Deployment evidence

The screenshots below document the live service, health check and successful prediction request.

### Render deployment dashboard

![Render deployment marked Live](deployment_evidence/04_render_live_deployment.webp)

### Cloud health check

![Cloud health endpoint response](deployment_evidence/01_cloud_health_check.webp)

### Swagger prediction request and response

![Swagger prediction test](deployment_evidence/03_swagger_predict_test.webp)

### Prediction response

![Cloud prediction response](deployment_evidence/02_cloud_prediction_response.webp)

## Reproducibility and limitations

- Keep `train.py`, `predict.py`, `requirements.txt`, Dockerfile and the model artefacts in sync.
- If training code or model artefacts change, regenerate the artefacts, commit the updated files, and redeploy.
- Do not commit credentials, access tokens or private configuration.
- The deployed free instance may sleep when inactive and is not intended for production use.
- Model predictions are uncertain estimates. The classification threshold is data-derived, not an SLA, and the observed 2023 performance limits operational use.
