import pandas as pd, numpy as np, joblib, json, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score

df = pd.read_csv("used_cars.csv")
df["price"]=df["price"].str.replace("$","",regex=False).str.replace(",","").astype(float)
df["milage"]=df["milage"].str.replace(" mi.","",regex=False).str.replace(",","").astype(float)
df["fuel_type"]=df["fuel_type"].replace({"–":np.nan,"not supported":np.nan})
df["clean_title"]=df["clean_title"].fillna("No")
df["hp"]=df["engine"].str.extract(r"(\d+\.?\d*)HP",expand=False).astype(float)
df["liters"]=df["engine"].str.extract(r"(\d+\.?\d*)\s*(?:L|Liter)",expand=False).astype(float)
df=df.drop(columns=["model","engine","ext_col","int_col","transmission"])
med={c:df[c].median() for c in ["hp","liters"]}
mode={c:df[c].mode()[0] for c in ["fuel_type","accident"]}
for c in med: df[c]=df[c].fillna(med[c])
for c in mode: df[c]=df[c].fillna(mode[c])
cats=["brand","fuel_type","accident","clean_title"]
num=["model_year","milage","hp","liters"]

def enc(d, cols=None):
    X=pd.get_dummies(d[num+cats],columns=cats,drop_first=True,dtype=float)
    if cols is not None: X=X.reindex(columns=cols,fill_value=0.0)
    return X

out={}
# ---------- regression (outliers removed like notebook)
q1,q3=df.price.quantile([.25,.75]); upper=q3+1.5*(q3-q1)
dr=df[df.price<=upper]
X=enc(dr); cols=list(X.columns); y=dr.price
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
reg={}
m=LinearRegression().fit(Xtr[["milage"]],ytr); p=m.predict(Xte[["milage"]])
out["Simple Linear (milage)"]=(mean_absolute_error(yte,p),r2_score(yte,p))
reg["Simple Linear (milage)"]=m
m=LinearRegression().fit(Xtr,ytr); p=m.predict(Xte)
out["Multiple Linear"]=(mean_absolute_error(yte,p),r2_score(yte,p)); reg["Multiple Linear"]=m
# polynomial deg3 on label-encoded small cols (no brand)
P=dr.drop(columns=["brand","price"]).copy()
fmap={"Gasoline":1,"Hybrid":2,"E85 Flex Fuel":3,"Diesel":4,"Plug-In Hybrid":5}
amap={"At least 1 accident or damage reported":1,"None reported":2}
cmap={"Yes":1,"No":2}
def penc(d):
    d=d[["model_year","milage","fuel_type","accident","clean_title","hp","liters"]].copy()
    d["fuel_type"]=d.fuel_type.map(fmap).fillna(1); d["accident"]=d.accident.map(amap); d["clean_title"]=d.clean_title.map(cmap)
    return d
Pp=penc(dr); a,b,c,d=train_test_split(Pp,y,test_size=.25,random_state=1)
pp=Pipeline([("s",StandardScaler()),("p",PolynomialFeatures(3)),("l",LinearRegression())]).fit(a,c)
p=pp.predict(b); out["Polynomial (deg 3)"]=(mean_absolute_error(d,p),r2_score(d,p)); reg["Polynomial (deg 3)"]=pp
print("REGRESSION"); [print(k,f"MAE={v[0]:,.0f} R2={v[1]:.3f}") for k,v in out.items()]

# ---------- classification
thr=df.price.median(); yc=(df.price>thr).astype(int)
Xc=enc(df); ccols=list(Xc.columns)
Xtr,Xte,ytr,yte=train_test_split(Xc,yc,test_size=.2,random_state=42,stratify=yc)
clf={
 "Logistic Regression":Pipeline([("s",StandardScaler()),("m",LogisticRegression(max_iter=1000))]),
 "Decision Tree":Pipeline([("s",StandardScaler()),("m",DecisionTreeClassifier(max_depth=3,min_samples_leaf=3,random_state=42))]),
 "Naive Bayes (Gaussian)":Pipeline([("s",StandardScaler()),("m",GaussianNB())]),
 "KNN (k=3)":Pipeline([("s",StandardScaler()),("m",KNeighborsClassifier(3))]),
 "SVM (RBF)":Pipeline([("s",StandardScaler()),("pca",PCA(2)),("m",SVC(kernel="rbf",C=1,probability=True,random_state=42))]),
}
cres={}
for k,m in clf.items():
    m.fit(Xtr,ytr); cres[k]=accuracy_score(yte,m.predict(Xte))
print("CLASSIFICATION"); [print(k,f"acc={v:.3f}") for k,v in cres.items()]
print("thr",thr,"upper",upper)

# refit chosen final models on all data for deployment? keep notebook split models (as evaluated)
joblib.dump(dict(reg=reg,clf=clf,cols=cols,ccols=ccols,thr=thr,upper=upper,med=med,mode=mode,
  reg_scores=out,clf_scores=cres,fmap=fmap,amap=amap,cmap=cmap,
  brands=sorted(df.brand.unique()),fuels=sorted(df.fuel_type.unique()),
  ranges=dict(year=(int(df.model_year.min()),int(df.model_year.max())),milage=(0,int(df.milage.max())),hp=(int(df.hp.min()),int(df.hp.max())),liters=(float(df.liters.min()),float(df.liters.max())))),
  "models.joblib",compress=3)
