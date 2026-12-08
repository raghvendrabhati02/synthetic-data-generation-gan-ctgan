📌 Project Title

Synthetic Data Generation for E-commerce using GAN & CTGAN


📌 Overview

This project builds an end-to-end pipeline to generate realistic synthetic e-commerce user behavior data using generative models.

The system transforms raw event-based user interaction data into structured features and applies CTGAN and a custom-built GAN to generate privacy-preserving synthetic datasets.


📌 Problem Statement

Real-world e-commerce datasets contain sensitive user information and cannot be freely shared.

This project addresses the challenge by:

Generating synthetic data with similar statistical properties
Preserving data utility for machine learning tasks
Enabling privacy-safe data usage


📌 Key Features
🔄 Event-level → user-level feature engineering
🤖 Synthetic data generation using:
CTGAN (baseline model)
Custom GAN (built from scratch using PyTorch)
📊 Evaluation using:
Statistical comparison (mean, std, correlation)
Machine learning utility testing
📈 Visualization:
Distribution plots
Correlation heatmaps
🧱 Modular project structure for scalability


📌 Methodology
1. Data Processing
Converted clickstream event data into user-level features
Created behavioral metrics like:
Total events
Purchase frequency
Conversion rate
2. Model Development
Implemented CTGAN for tabular data generation
Built a custom GAN architecture using PyTorch:
Generator (data synthesis)
Discriminator (real vs fake classification)
3. Evaluation Strategy (Key Highlight)

Synthetic data quality was evaluated using:

📊 Statistical similarity
🤖 ML utility test
Train model on synthetic data
Test on real data


📌 Results
Model	Accuracy
CTGAN	~0.50
Custom GAN (initial)	~0.37
Custom GAN (tuned)	~0.50


👉 Demonstrates that:

CTGAN performs well for tabular data
Custom GAN can match performance after tuning


📌 Tech Stack
Python
Pandas, NumPy
Scikit-learn
PyTorch
CTGAN
Matplotlib, Seaborn


📌 Project Structure
synthetic-data-project/
│
├── data/
├── models/
├── evaluation/
├── notebook/
├── main.py
├── requirements.txt
└── README.md


📌 How to Run
pip install -r requirements.txt
python main.py


📌 Key Learnings
Generating synthetic data is not enough — evaluation is critical
GANs require careful tuning for stability
Specialized models like CTGAN outperform generic GANs on tabular data


📌 Future Improvements
Conditional GAN for labeled data generation
Differential privacy integration
API deployment using FastAPI
Real-time synthetic data generation


## Complete Platform Features

### Dataset management
- Dataset overview, schema, descriptive statistics, missing values, and duplicate rows
- CSV upload with validation and automatic dataset replacement
- Automated data-quality checks
- Dataset preview and memory usage

### Synthetic generation
- CTGAN and custom PyTorch tabular GAN support
- Configurable row counts and model selection
- Conditional generation using exact values and numeric constraints
- CSV download for generated datasets

### Evaluation and visualization
- Statistical similarity: KS, mean, and correlation similarity
- Train-on-synthetic, test-on-real utility evaluation
- Real-versus-synthetic distribution plots
- Correlation and model-comparison charts
- Overall quality score and JSON reports

### Privacy
- Duplicate-record rate
- Nearest-neighbor distance
- Privacy score
- Mask, drop, and jitter protection modes

### Platform capabilities
- Multi-section Streamlit dashboard
- Model comparison
- Experiment history
- API documentation playground
- HTML and JSON report endpoints
- Docker deployment and GitHub Actions testing

## API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Service and dataset status |
| `/dataset/overview` | GET | Schema, preview, missing values, and statistics |
| `/dataset/quality` | GET | Automated data-quality checks |
| `/dataset/upload` | POST | Upload a replacement CSV dataset |
| `/models` | GET | Available synthetic-data models |
| `/generate` | POST/GET | Generate synthetic records |
| `/generate/conditional` | POST | Generate records with conditions and constraints |
| `/privacy/analyze` | POST | Analyze disclosure and duplicate risk |
| `/privacy/mask` | POST | Mask, drop, or jitter sensitive columns |
| `/evaluate` | GET | Calculate quality, utility, and privacy metrics |
| `/compare` | GET | Compare CTGAN and custom GAN |
| `/experiments` | GET/POST | View or create experiments |
| `/report/html` | GET | Generate an HTML quality report |

Example:

```json
POST /generate
{"n": 500, "model": "ctgan"}
```

## Run Locally

```bash
pip install -r requirements.txt
py -3.11 -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
set API_URL=http://127.0.0.1:8000
py -3.11 -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open:
- Dashboard: `http://127.0.0.1:8501`
- API: `http://127.0.0.1:8000`
- Swagger: `http://127.0.0.1:8000/docs`

## Run with Docker

```bash
docker build -t synthetic-data-studio .
docker run -p 8000:8000 synthetic-data-studio
```