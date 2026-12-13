import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agents"))
import joblib, numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import framework as fw

m = joblib.load("models/models.pkl")
mon = fw.MonitoringAgent("data/test_stream.parquet", m["feats"], m["median"], m["classes"])
alert = fw.AnalysisAgent(m).analyse(mon)[0]
y = (mon.truth != "Benign").astype(int)
iso = (m["iso"].predict(mon.X) == -1).astype(int)
b = (mon.p_bad > 0.5).astype(int)
for name, p in [("Model B only", b), ("Isolation Forest only", iso), ("Combined (ours)", alert.astype(int))]:
    fpr = ((p == 1) & (y == 0)).sum() / (y == 0).sum()
    print(f"{name:22s} Acc {accuracy_score(y,p):.4f}  Prec {precision_score(y,p):.4f}  "
          f"Rec {recall_score(y,p):.4f}  F1 {f1_score(y,p):.4f}  FPR {fpr:.4f}")