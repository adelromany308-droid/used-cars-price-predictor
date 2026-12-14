"""Trains every model of the two notebooks and saves them in models.joblib.  Run:  python train.py"""
import pandas as pd, numpy as np, joblib, warnings, sklearn
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder, SplineTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
from features import *

raw = pd.read_csv("used_cars.csv")
full = clean_raw(raw)                                   # keeps the text columns
base = full.drop(columns=["model", "engine", "ext_col", "int_col", "transmission"])
med = {c: base[c].median() for c in ["hp", "liters"]}
mode = {c: base[c].mode()[0] for c in ["fuel_type", "accident"]}
for c in med: base[c] = base[c].fillna(med[c])
for c in mode: base[c] = base[c].fillna(mode[c])

# ------------------------------------------------ REGRESSION (regression notebook)
q1, q3 = base.price.quantile([.25, .75]); upper = q3 + 1.5 * (q3 - q1)
dr = base[base.price <= upper]
Xr = pd.get_dummies(dr, columns=["brand", "fuel_type", "accident", "clean_title"], drop_first=True).drop("price", axis=1)
yr = dr.price; reg_cols = list(Xr.columns)
a, b, c, d = train_test_split(Xr, yr, test_size=.2, random_state=42)
reg, reg_scores = {}, {}
def score(name, m, Xt, yt, p):
    reg[name] = m
    reg_scores[name] = dict(MAE=mean_absolute_error(yt, p), RMSE=float(np.sqrt(mean_squared_error(yt, p))), R2=r2_score(yt, p))
m = LinearRegression().fit(a[["milage"]], c); score("Simple Linear (milage)", m, b, d, m.predict(b[["milage"]]))
m = LinearRegression().fit(a, c); score("Multiple Linear (all features)", m, b, d, m.predict(b))
FMAP = {"Gasoline": 1, "Hybrid": 2, "E85 Flex Fuel": 3, "Diesel": 4, "Plug-In Hybrid": 5}
AMAP = {"At least 1 accident or damage reported": 1, "None reported": 2}; CMAP = {"Yes": 1, "No": 2}
POLY_COLS = ["model_year", "milage", "fuel_type", "accident", "clean_title", "hp", "liters"]
def poly_enc(d_):
    d_ = d_[POLY_COLS].copy()
    d_["fuel_type"] = d_.fuel_type.map(FMAP).fillna(1); d_["accident"] = d_.accident.map(AMAP); d_["clean_title"] = d_.clean_title.map(CMAP)
    return d_
Xp = poly_enc(dr); a, b, c, d = train_test_split(Xp, yr, test_size=.25, random_state=1)
m = Pipeline([("s", StandardScaler()), ("p", PolynomialFeatures(3)), ("l", LinearRegression())]).fit(a, c)
score("Polynomial (degree 3)", m, b, d, m.predict(b))

# ------------------------------------------------ CLASSIFICATION (classification notebook)
thr = base.price.median()
# (a) improved Logistic Regression + Decision Tree: rich feature table
feat = add_features(full.assign(target=(full.price > thr).astype(int)))
X = feat[NUM_COLS + CAT_COLS + ["etext"]]; y = feat["target"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
kf = StratifiedKFold(5, shuffle=True, random_state=42)
prep_lr = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT_COLS),
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUM_COLS),
    ("spline", Pipeline([("imputer", SimpleImputer(strategy="median")), ("spline", SplineTransformer(n_knots=6, degree=3)), ("scaler", StandardScaler())]), SPLINE_COLS),
    ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True), "etext")])
g = GridSearchCV(Pipeline([("prep", prep_lr), ("model", LogisticRegression(max_iter=5000))]), {"model__C": [0.3, 1, 3, 10]}, cv=kf, n_jobs=-1).fit(Xtr, ytr)
lr = g.best_estimator_; print("LR best", g.best_params_)
prep_dt = ColumnTransformer([("num", "passthrough", NUM_COLS), ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT_COLS)], sparse_threshold=0)
g = GridSearchCV(Pipeline([("prep", prep_dt), ("imputer", SimpleImputer(strategy="median")), ("model", DecisionTreeClassifier(random_state=42))]),
                 {"model__max_depth": [5, 6, 7, 8, 9, 10, 12], "model__min_samples_leaf": [1, 3, 5, 10], "model__criterion": ["gini", "entropy"], "model__ccp_alpha": [0, 0.0005, 0.001]},
                 cv=kf, n_jobs=-1).fit(Xtr[NUM_COLS + CAT_COLS], ytr)
dt = g.best_estimator_; print("DT best", g.best_params_)
clf, clf_scores = {"Logistic Regression": lr, "Decision Tree": dt}, {}
clf_scores["Logistic Regression"] = accuracy_score(yte, lr.predict(Xte))
clf_scores["Decision Tree"] = accuracy_score(yte, dt.predict(Xte[NUM_COLS + CAT_COLS]))
# (b) the other notebook models use the simple one-hot table
bc = base.assign(target=(base.price > thr).astype(int)).drop(columns=["price"])
Xb = pd.get_dummies(bc, columns=CAT_COLS, drop_first=True, dtype=int).drop("target", axis=1); basic_cols = list(Xb.columns)
a, b, c, d = train_test_split(Xb, bc.target, test_size=.2, random_state=42, stratify=bc.target)
basic = {"SVM (linear, all features)": Pipeline([("s", StandardScaler()), ("m", SVC(kernel="linear", C=1))]),
         "KNN (k=3)": Pipeline([("s", StandardScaler()), ("m", KNeighborsClassifier(3))]),
         "Naive Bayes (Gaussian)": Pipeline([("fs", SelectKBest(f_classif, k=10)), ("m", GaussianNB(var_smoothing=1e-10))])}
for k, m in basic.items():
    m.fit(a, c); clf[k] = m; clf_scores[k] = accuracy_score(d, m.predict(b))

print("REG", {k: {a_: round(b_, 3) for a_, b_ in v.items()} for k, v in reg_scores.items()}); print("CLS", {k: round(v, 4) for k, v in clf_scores.items()})
bt = full.groupby("brand")["model"].apply(lambda s: s.value_counts().index.tolist()[:60]).to_dict()
joblib.dump(dict(reg=reg, clf=clf, reg_cols=reg_cols, basic_cols=basic_cols, reg_scores=reg_scores, clf_scores=clf_scores,
                 thr=thr, upper=upper, med=med, mode=mode, fmap=FMAP, amap=AMAP, cmap=CMAP, poly_cols=POLY_COLS,
                 brands=sorted(base.brand.unique()), models_by_brand=bt,
                 transmissions=full.transmission.value_counts().index.tolist()[:20],
                 ranges=dict(year=(int(base.model_year.min()), int(base.model_year.max())), hp=(int(base.hp.min()), int(base.hp.max())),
                             liters=(float(base.liters.min()), float(base.liters.max()))),
                 sklearn_version=sklearn.__version__), "models.joblib", compress=3)
print("sklearn", sklearn.__version__)
