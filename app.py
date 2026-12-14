import streamlit as st, pandas as pd, numpy as np, joblib
from features import add_features, engine_text, NUM_COLS, CAT_COLS

st.set_page_config(page_title="Used Cars — Price Predictor", page_icon="🚗", layout="wide")

@st.cache_resource
def load():
    return joblib.load("models.joblib")
M = load(); R = M["ranges"]

st.title("🚗 Used Cars — Price Predictor")
st.caption("Regression estimates the price · Classification says Cheap or Expensive · trained on 4,009 used cars.")

FUELS = ["Gasoline", "Hybrid", "E85 Flex Fuel", "Diesel", "Plug-In Hybrid", "Electric / not listed"]
with st.sidebar:
    st.header("Car details")
    brand = st.selectbox("Brand", M["brands"], index=M["brands"].index("Toyota") if "Toyota" in M["brands"] else 0)
    model_name = st.selectbox("Model", M["models_by_brand"].get(brand, ["Other"]))
    year = st.slider("Model year", R["year"][0], R["year"][1], 2018)
    milage = st.number_input("Mileage (mi)", 0, 500000, 50000, step=1000)
    fuel = st.selectbox("Fuel type", FUELS, index=0)
    hp = st.slider("Horsepower", R["hp"][0], R["hp"][1], 250)
    liters = st.slider("Engine size (L)", R["liters"][0], R["liters"][1], 2.5, step=0.1)
    cyl = st.selectbox("Cylinders", [3, 4, 5, 6, 8, 10, 12], index=3)
    turbo = st.checkbox("Turbo / supercharged")
    trans = st.selectbox("Transmission", M["transmissions"])
    accident = st.radio("Accident history", ["None reported", "At least 1 accident or damage reported"])
    clean = st.radio("Clean title", ["Yes", "No"])

is_ev = fuel == "Electric / not listed"
fuel_basic = "Gasoline" if is_ev else fuel          # the simple models were trained with missing fuel = Gasoline
raw_row = pd.DataFrame([dict(brand=brand, model=model_name, model_year=year, milage=float(milage),
                             fuel_type=np.nan if is_ev else fuel, accident=accident, clean_title=clean,
                             engine=engine_text(hp, liters, cyl, turbo, fuel), transmission=trans,
                             hp=float(hp), liters=np.nan if is_ev else float(liters))])
FEAT = add_features(raw_row)
X_rich = FEAT[NUM_COLS + CAT_COLS + ["etext"]]

def onehot(cols):
    d = pd.DataFrame([dict(model_year=year, milage=float(milage), hp=float(hp), liters=float(liters), brand=brand,
                           fuel_type=fuel_basic, accident=accident, clean_title=clean)])
    d = pd.get_dummies(d, columns=["brand", "fuel_type", "accident", "clean_title"], dtype=float)
    return d.reindex(columns=cols, fill_value=0.0)

def poly_input():
    d = pd.DataFrame([dict(model_year=year, milage=float(milage), fuel_type=fuel_basic, accident=accident,
                           clean_title=clean, hp=float(hp), liters=float(liters))])[M["poly_cols"]]
    d["fuel_type"] = d.fuel_type.map(M["fmap"]).fillna(1); d["accident"] = d.accident.map(M["amap"]); d["clean_title"] = d.clean_title.map(M["cmap"])
    return d

t1, t2, t3 = st.tabs(["💰 Price (Regression)", "🏷️ Cheap / Expensive (Classification)", "📊 Model scores"])

with t1:
    name = st.selectbox("Regression model", list(M["reg"]), index=2)
    m = M["reg"][name]
    x = onehot(M["reg_cols"])[["milage"]] if name.startswith("Simple") else poly_input() if name.startswith("Poly") else onehot(M["reg_cols"])
    price = max(float(m.predict(x)[0]), 0); mae = M["reg_scores"][name]["MAE"]
    st.metric("Estimated price", f"${price:,.0f}")
    st.write(f"Typical error of this model (MAE): **±${mae:,.0f}**  →  likely range ${max(price - mae, 0):,.0f} – ${price + mae:,.0f}")
    if price > M["upper"]:
        st.warning("The regression models were trained on cars up to about $99k (outliers removed), so predictions above that are unreliable.")

with t2:
    name = st.selectbox("Classification model", list(M["clf"]), index=0)
    m = M["clf"][name]
    if name == "Logistic Regression": x = X_rich
    elif name == "Decision Tree": x = X_rich[NUM_COLS + CAT_COLS]
    else: x = onehot(M["basic_cols"])
    pred = int(m.predict(x)[0])
    st.metric(f"Class (threshold = median price ${M['thr']:,.0f})", "Expensive" if pred else "Cheap")
    if hasattr(m, "predict_proba"):
        p = float(m.predict_proba(x)[0][1]); st.progress(p, text=f"Probability of 'Expensive': {p:.0%}")
    if name in ("Logistic Regression", "Decision Tree"):
        st.caption("This model also uses the model name, transmission, cylinders and turbo flag.")

with t3:
    c1, c2 = st.columns(2)
    c1.subheader("Regression"); c1.dataframe(pd.DataFrame(M["reg_scores"]).T.round(3))
    c2.subheader("Classification (test accuracy)"); c2.dataframe(pd.Series(M["clf_scores"], name="Accuracy").sort_values(ascending=False).round(4))
