import pandas as pd, numpy as np, joblib, time
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.ensemble import IsolationForest
import lightgbm as lgb

df = pd.read_parquet("data/arm_pcap_data.parquet")
df = df[~df["MalwareFamily"].isin(["Unknown", "Agent"])]
df = df.replace([np.inf, -np.inf], np.nan)
feats = [c for c in df.columns if c not in ("Hash", "MalwareFamily", "Arch")]
df = df.drop_duplicates(subset=feats + ["MalwareFamily"])
df["Hash"] = df["Hash"].fillna(pd.Series("nohash_" + df.index.astype(str), index=df.index))
print("Rows:", len(df))

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
tr, te = next(sgkf.split(df, df["MalwareFamily"], groups=df["Hash"]))
train, test = df.iloc[tr], df.iloc[te].copy()
med = train[feats].median()
Xtr, Xte = train[feats].fillna(med), test[feats].fillna(med)

le = LabelEncoder().fit(df["MalwareFamily"])
ytr, yte = le.transform(train["MalwareFamily"]), le.transform(test["MalwareFamily"])
clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=42, verbose=-1)
clf.fit(Xtr, ytr)
pred = clf.predict(Xte)
print("\n=== MODEL A: Family name ===")
print("Accuracy:", round(accuracy_score(yte, pred), 4), "Macro F1:", round(f1_score(yte, pred, average="macro"), 4))
print(classification_report(yte, pred, target_names=le.classes_, digits=4))

ybtr = (train["MalwareFamily"] != "Benign").astype(int)
ybte = (test["MalwareFamily"] != "Benign").astype(int)
bin_clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=42, verbose=-1)
bin_clf.fit(Xtr, ybtr)
bp = bin_clf.predict(Xte)
print("=== MODEL B: Bad or normal ===")
print("Accuracy:", round(accuracy_score(ybte, bp), 4), "F1:", round(f1_score(ybte, bp), 4),
      "| normal wrongly flagged:", round(bp[ybte.values == 0].mean(), 4))

iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
iso.fit(Xtr[train["MalwareFamily"] == "Benign"])
anom = iso.predict(Xte) == -1
print("=== MODEL C: Isolation Forest ===")
print("Attacks caught:", round(anom[ybte.values == 1].mean(), 4),
      "| normal wrongly flagged:", round(anom[ybte.values == 0].mean(), 4))

# Write LightGBM predictions into the test stream for the agents
t = time.perf_counter()
test["p_bad"] = bin_clf.predict_proba(Xte)[:, 1]
fp = clf.predict_proba(Xte)
lgb_ms = (time.perf_counter() - t) * 1000 / len(Xte)
for j, c in enumerate(le.classes_):
    test["prob_" + c] = fp[:, j]
test.to_parquet("data/test_stream.parquet")
joblib.dump({"iso": iso, "classes": list(le.classes_), "feats": feats, "median": med, "lgb_ms": lgb_ms}, "models/models.pkl")
print("\nSaved models/models.pkl and data/test_stream.parquet")