# ml-project-sapling

A modular, production-ready machine learning project template designed for experimentation, automated testing, and Databricks deployment.

## Project Structure

```text
ml-project-sapling/
├── .github/workflows/       # CI/CD pipelines (ci.yml, deploy.yml)
├── data/
│   ├── raw/                 # Immutable original datasets
│   └── processed/           # Cleaned and transformed datasets
├── deployment/              # Deployment configs and artifacts
├── docs/
│   └── architecture.md      # System design and architecture notes
├── notebooks/               # Exploratory data analysis and prototyping
├── resources/               # Databricks jobs and bundle resources
├── scripts/                 # Executable pipeline entry points
├── src/ml_project/
│   ├── data/                # Ingestion and validation
│   ├── features/            # Feature engineering
│   ├── models/              # Training, tuning, and prediction
│   ├── evaluation/          # Model evaluation metrics
│   ├── optimization/        # Inventory optimization decisions
│   ├── pipelines/           # End-to-end pipeline orchestration
│   ├── serving/             # Model loading and inference
│   └── utils/               # Shared config and logging
├── tests/
│   ├── unit/                # Unit tests
│   └── integration/         # Integration tests
├── .env.example             # Environment variable template
├── .gitignore               # Git ignore rules
├── Makefile                 # Common task shortcuts
├── pyproject.toml           # Project metadata and tool configs
└── requirements.txt         # Python dependencies
```

## Quick Setup

Run the following command to scaffold the directory structure, placeholder files, and `.gitignore` rules for tracking empty directories in Git (since Git does not track empty folders by default):

```bash
mkdir -p .github/workflows \
  data/{raw,processed} \
  notebooks \
  src/ml_project/{data,features,models,evaluation,optimization,serving,pipelines,utils} \
  tests/{unit,integration} \
  scripts deployment resources docs && \
touch \
  .github/workflows/{ci.yml,deploy.yml} \
  src/ml_project/__init__.py \
  src/ml_project/data/{__init__.py,ingestion.py,validation.py} \
  src/ml_project/features/{__init__.py,engineering.py} \
  src/ml_project/models/{__init__.py,train.py,predict.py,tune.py} \
  src/ml_project/evaluation/{__init__.py,metrics.py} \
  src/ml_project/optimization/{__init__.py,optimizer.py} \
  src/ml_project/serving/{__init__.py,inference.py} \
  src/ml_project/pipelines/__init__.py \
  src/ml_project/utils/{__init__.py,config.py,logger.py} \
  tests/unit/__init__.py \
  tests/integration/__init__.py \
  docs/architecture.md \
  data/raw/.gitkeep \
  data/processed/.gitkeep \
  notebooks/.gitkeep \
  scripts/.gitkeep \
  deployment/.gitkeep \
  resources/.gitkeep \
  .env.example \
  .gitignore \
  Makefile \
  pyproject.toml \
  requirements.txt \
  README.md && \
cat <<'EOF' >> .gitignore

# Ignore datasets while keeping empty data directories tracked in Git
data/raw/*
data/processed/*
!data/raw/.gitkeep
!data/processed/.gitkeep
EOF
```

When making your initial commit, stage the project (including `.gitkeep` files) and push:

```bash
git add .
git commit -m "Initial project structure"
git push -u origin main
```

## Component Responsibilities

| Component | Responsibility |
| :--- | :--- |
| `data/` | Raw and processed datasets |
| `notebooks/` | Exploration and experimentation |
| `scripts/` | Executable pipeline entry points |
| `src/ml_project/data/` | Data loading and validation |
| `src/ml_project/features/` | Feature engineering |
| `src/ml_project/models/` | Model training, tuning, and prediction |
| `src/ml_project/evaluation/` | Evaluation metrics and performance checks |
| `src/ml_project/optimization/` | Inventory optimization decisions |
| `src/ml_project/pipelines/` | End-to-end orchestration logic |
| `src/ml_project/serving/` | Loading models and generating predictions |
| `src/ml_project/utils/` | Shared configuration and logging |
| `tests/` | Automated unit and integration tests |
| `resources/` | Databricks jobs and deployment resources |
| `.github/workflows/` | CI/CD automation |

## CI/CD Workflows

| Workflow | Purpose | Trigger |
| :--- | :--- | :--- |
| `ci.yml` | Validate Python code, run linting, and execute tests | Push / Pull Request |
| `deploy.yml` | Deploy ML jobs, code, and resources to Databricks | Merge to `main` or manual trigger |