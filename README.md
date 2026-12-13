# 🚗 Used Cars Price Predictor

Machine learning project that **predicts the price of a used car** (regression) and **classifies it as Cheap or Expensive** (classification), with an interactive **Streamlit** web app.

<!-- Live demo: add your Streamlit link here after deploying, e.g. https://your-app.streamlit.app -->

## Dataset
`used_cars.csv` — 4,009 used cars with brand, model year, mileage, fuel type, engine, accident history, title status and price.

## Preprocessing
- Converted `price` and `milage` from text to numbers.
- Extracted horsepower (`hp`) and engine size (`liters`) from the `engine` text.
- Treated `–` / `not supported` fuel types as missing; empty `clean_title` = "No".
- Missing values: median for numeric columns, mode for categorical columns.
- One-hot encoding for categorical columns, `StandardScaler` for scaling.
- Regression: outliers removed with the IQR rule (price > ~$99k).
- Classification target: `Cheap` (price ≤ median $31,000) vs `Expensive`.

## Models and results

**Regression (predict price)**

| Model | MAE | R² |
|---|---|---|
| Simple Linear (mileage) | $12,969 | 0.376 |
| Multiple Linear | $8,578 | 0.689 |
| Polynomial (degree 3) | $7,622 | **0.729** |

**Classification (Cheap / Expensive)**

| Model | Test accuracy |
|---|---|
| Logistic Regression | **89.5%** |
| Decision Tree | 86.2% |
| SVM (RBF) | 86.0% |
| KNN (k=3) | 85.5% |
| Naive Bayes (Gaussian) | 58.2% |

## Project structure
```
├── app.py              # Streamlit app
├── train.py            # trains all models and saves models.joblib
├── models.joblib       # trained models
├── used_cars.csv       # dataset
└── requirements.txt
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
To retrain the models: `python train.py`

## Limitations
Regression models were trained without luxury outliers, so predictions above ~$99k are unreliable.

## Tech stack
Python · scikit-learn · pandas · NumPy · Streamlit

## Author
**Romany Adel** — AI student, Faculty of Computers and Artificial Intelligence, Minya University.
