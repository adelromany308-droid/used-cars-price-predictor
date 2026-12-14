# 🚗 Used Cars Price Predictor

Machine learning project that **predicts the price of a used car** (regression) and **classifies it as Cheap or Expensive** (classification), with an interactive **Streamlit** web app.

<!-- Live demo: add your Streamlit link here after deploying, e.g. https://your-app.streamlit.app -->

## Dataset
`used_cars.csv` — 4,009 used cars: brand, model, model year, mileage, fuel type, engine, transmission, accident history, title status and price.

## Preprocessing
- `price` and `milage` converted from text to numbers; horsepower (`hp`) and engine size (`liters`) extracted from the `engine` text.
- `–` / `not supported` fuel types treated as missing; empty `clean_title` = "No".
- Missing values: median (numeric) / mode (categorical). One-hot encoding + `StandardScaler`.
- Regression: outliers removed with the IQR rule (price > ~$99k).
- Classification target: `Cheap` (price ≤ median, $31,000) vs `Expensive`.

## Results

**Regression (predict the price)**

| Model | MAE | R² |
|---|---|---|
| Simple Linear (mileage) | ~$12,969 | 0.376 |
| Multiple Linear | ~$8.6k | 0.689 |
| Polynomial (degree 3) | **~$7,622** | **0.729** |

**Classification (Cheap / Expensive), test accuracy**

| Model | Accuracy |
|---|---|
| **Logistic Regression** (improved) | **92.6%** |
| SVM (linear, all features) | 89.2% |
| Decision Tree (tuned) | 88.3% |
| Naive Bayes (Gaussian, SelectKBest) | 86.3% |
| KNN (k=3) | 85.5% |

(The notebook also contains SVM with PCA and a text-based Naive Bayes; they are not in the web app.)

### How Logistic Regression and the Decision Tree were improved
Engineered features (age, log mileage, mileage per year, power per liter, luxury-brand flag), numbers extracted from the engine / transmission text (cylinders, turbo, electric, automatic, speeds), splines, TF-IDF on the engine + transmission + model text, and hyper-parameters chosen by cross-validation on the training set only. Logistic Regression went from 89% to 92.6% and the Decision Tree from 85% to 88%.

## Project structure
```
├── app.py                           # Streamlit app
├── features.py                      # shared cleaning + feature engineering
├── train.py                         # trains all models -> models.joblib
├── models.joblib                    # trained models
├── used_cars.csv                    # dataset
├── used_cars_regression.ipynb
├── used_cars_classification.ipynb
└── requirements.txt
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Retrain the models: `python train.py`

## Limitations
Regression models were trained without luxury outliers, so predictions above ~$99k are unreliable. Accuracy of the classifier is limited (~92%) because cars priced near the median are hard to separate.

## Tech stack
Python · scikit-learn · pandas · NumPy · Streamlit

## Author
**Romany Adel** — AI student, Faculty of Computers and Artificial Intelligence, Minya University.
