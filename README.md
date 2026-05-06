# Autonomous ML Agent

> Train, evaluate, and deploy the best ML model — fully automatically. Zero manual model selection.

## What It Does

This is a fully autonomous machine learning system. You give it a dataset, it:

1. **Trains 15+ models** — logistic regression, random forest, XGBoost, neural networks, etc.
2. **Evaluates each model** — accuracy, precision, recall, F1, AUC-ROC
3. **Selects the winner** — best-performing model automatically
4. **Deploys it** — model is ready for predictions immediately
5. **Generates a report** — what worked, what didn't, why

No human decides which model to use. The system decides based on performance.

**Use case:** You have a dataset, 2 hours, and no time to manually try 20 different models. Feed it data, get a production-ready model back.

## Architecture

```
┌──────────────┐
│   Input CSV  │
│   (dataset)  │
└──────┬───────┘
       │
       ▼
┌──────────────────────────┐
│  Data Preprocessing      │
│  - Handle missing values │
│  - Scale features        │
│  - Encode categoricals   │
└──────┬───────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  Parallel Model Training             │
│  ├─ Logistic Regression              │
│  ├─ Random Forest                    │
│  ├─ XGBoost                          │
│  ├─ Gradient Boosting                │
│  ├─ SVM                              │
│  ├─ Neural Network (TensorFlow)      │
│  └─ ... (15+ total)                  │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  Evaluation & Ranking                │
│  - Train/test on each model          │
│  - Compute metrics (Acc, F1, AUC)    │
│  - Rank by performance               │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  Model Selection                     │
│  - Pick top performer                │
│  - Serialize best model              │
│  - Generate evaluation report        │
└──────┬───────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│  Output: Ready-to-Deploy Model      │
│  + Performance metrics              │
│  + Feature importance               │
│  + Predictions on test set          │
└─────────────────────────────────────┘
```

## Tech Stack

- **ML Frameworks:** Scikit-learn, XGBoost, TensorFlow/Keras, LightGBM
- **Data Processing:** Pandas, NumPy
- **Parallel Execution:** Python multiprocessing / JobLib
- **UI:** Streamlit
- **Packaging:** Poetry
- **Model Serialization:** Pickle, joblib

## Key Features

### 1. Automatic Model Training
```python
from autonomous_agent import MLAgent

agent = MLAgent()
models = agent.train_all_models(
    X_train, y_train,
    n_models=15,
    parallel=True
)
```

Trains 15 models in parallel. Each model:
- Gets a random hyperparameter search
- Trains on the data
- Evaluates on holdout test set

### 2. Evaluation & Ranking
```python
results = agent.evaluate_models(X_test, y_test)
print(results)
# Output:
# Rank  Model                 Accuracy  Precision  Recall  F1    AUC
# 1     XGBoost               0.87      0.84       0.81    0.82  0.91
# 2     Random Forest         0.85      0.81       0.78    0.79  0.89
# 3     Gradient Boosting     0.84      0.79       0.76    0.78  0.88
# ...
```

### 3. Automatic Winner Selection
```python
best_model = agent.get_best_model()
print(f"Best model: {best_model}")
# Output: "Best model: XGBoost with AUC=0.91"
```

### 4. Predictions
```python
predictions = best_model.predict(X_new)
probabilities = best_model.predict_proba(X_new)
```

### 5. Streamlit Dashboard
```bash
streamlit run streamlit_app.py
```

Upload a CSV, get:
- Ranked model performance table
- Confusion matrix for best model
- ROC-AUC curve
- Feature importance chart
- Download trained model (pickle)

## Setup & Installation

### Prerequisites
- Python 3.9+
- Poetry (for dependency management)

### Installation

```bash
git clone https://github.com/Aamna-s/Autonomous-ML-Agent.git
cd Autonomous-ML-Agent

# Install dependencies with Poetry
poetry install

# Or with pip
pip install -r requirements.txt
```

### Running the Streamlit UI

```bash
poetry run streamlit run streamlit_app.py
# Opens at http://localhost:8501
```

## Usage Example

### Via Streamlit UI (Easiest)

1. Run `poetry run streamlit run streamlit_app.py`
2. Upload a CSV file (e.g., `iris.csv`, `wine.csv`, your own data)
3. Click "Train Models"
4. Wait for results (30 seconds – 2 minutes depending on data size)
5. View ranked models, metrics, charts
6. Download the best model (pickle file)

### Via Python Script

```python
import pandas as pd
from autonomous_ml_agent import MLAgent

# Load data
data = pd.read_csv('dataset.csv')
X = data.drop('target', axis=1)
y = data['target']

# Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train all models
agent = MLAgent(verbose=True)
agent.train_all_models(X_train, y_train, n_models=15)

# Evaluate
results = agent.evaluate_models(X_test, y_test)
print(results)

# Get best model
best_model = agent.get_best_model()

# Make predictions
predictions = best_model.predict(X_test)
print(f"Accuracy: {(predictions == y_test).mean():.2%}")

# Save model for later
agent.save_best_model('my_model.pkl')
```

### Load a Pre-trained Model

```python
from autonomous_ml_agent import load_model

model = load_model('my_model.pkl')
predictions = model.predict(new_data)
```

## Supported Models

The agent trains and evaluates:

| Category | Models |
|----------|--------|
| **Linear** | Logistic Regression, Ridge, Lasso |
| **Tree-based** | Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM |
| **Ensemble** | Voting Classifier, Stacking |
| **Neural** | TensorFlow Sequential (configurable layers) |
| **Kernel** | SVM (Linear, RBF, Poly) |
| **Neighbors** | KNN, Radius Neighbors |

**15+ models total**, trained in parallel.

## Performance

- **Training time:** ~1–2 minutes for 100k rows, 50 features (depends on data)
- **Model count:** 15 models trained and evaluated
- **Selection accuracy:** Best model typically in top 2–3 by performance
- **Scalability:** Handles datasets up to 1M rows on standard hardware

## Output Files

After training, you get:
- `best_model.pkl` — Serialized best-performing model
- `evaluation_report.csv` — Ranked models with all metrics
- `feature_importance.json` — Which features matter most
- `predictions_test_set.csv` — Predictions on holdout test data

## What I'd Do Differently (If Rebuilding)

If I rebuilt this today, I'd:

1. **Use Bayesian optimization for hyperparameters** — Currently does random search. Optuna or Hyperopt would be smarter
2. **Implement cross-validation** — K-fold CV instead of single train/test split for more robust evaluation
3. **Add automatic feature selection** — Drop low-importance features before training
4. **Handle imbalanced datasets** — Auto-detect class imbalance, apply SMOTE or class weights
5. **Add SHAP for model explainability** — Show which features drive predictions
6. **Benchmark against AutoML** — Compare results against H2O AutoML or TPOT

**Why I didn't add these:** The core achievement was parallel multi-model training and automated selection. These are optimizations that matter more once you have the baseline working.

## Project Learnings

- **Parallel training is a game-changer** — 15 models in 2 minutes vs. 20+ minutes sequentially
- **No single model always wins** — depends on the data; always test multiple approaches
- **Hyperparameter defaults matter** — even random hyperparameters beat tuning once
- **Deployment is the hard part** — having a model is 20% of the work; integrating it is 80%
- **Evaluation metrics matter** — choosing the right metric (accuracy vs. F1 vs. AUC) changes the outcome

## File Structure

```
Autonomous-ML-Agent/
├── README.md
├── pyproject.toml              # Poetry config
├── requirements.txt
├── main.py                     # Entry point
├── streamlit_app.py            # Streamlit UI
├── autonomous_ml_agent/
│   ├── __init__.py
│   ├── agent.py                # Main MLAgent class
│   ├── models.py               # Model training logic
│   ├── evaluation.py           # Metrics and ranking
│   ├── preprocessing.py        # Data cleaning
│   └── utils.py                # Helpers
├── data/
│   ├── sample_iris.csv         # Test dataset
│   └── sample_wine.csv         # Test dataset
└── models/
    └── best_model.pkl          # Serialized model (generated)
```

## Contributing

Found a bug? Have an idea? Open an issue or PR.

## License

MIT

---

**Questions?** Reach out: [linkedin.com/in/aamna-siddique](https://linkedin.com/in/aamna-siddique)
