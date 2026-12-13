import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "agents"))
import joblib, pandas as pd
import matplotlib.pyplot as plt
import framework as fw

m = joblib.load("models/models.pkl")
mon = fw.MonitoringAgent("data/test_stream.parquet", m["feats"], m["median"], m["classes"])
res = fw.AnalysisAgent(m).analyse(mon)

rows = []
for a in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
    fw.ALPHA = a
    ver = fw.VerificationAgent(":memory:")
    r = fw.run("trust_graded", mon, res, ver)
    r["ALPHA"] = a
    rows.append(r)
    print("ALPHA", a, "done")

base = fw.run("block_on_alert", mon, res, fw.VerificationAgent(":memory:"))
out = pd.DataFrame(rows).set_index("ALPHA")
cols = ["malicious_devices_isolated_%", "benign_devices_wrongly_blocked_%",
        "malicious_flows_leaked_%", "benign_flows_lost_%"]
print(out[cols])
out.to_csv("logs/tuning.csv")

plt.figure(figsize=(6, 4))
plt.plot(out["benign_flows_lost_%"], out["malicious_flows_leaked_%"], "o-", label="Trust-graded (ours)")
for a, r in out.iterrows():
    plt.annotate(f"α={a}", (r["benign_flows_lost_%"], r["malicious_flows_leaked_%"]), fontsize=8)
plt.scatter(base["benign_flows_lost_%"], base["malicious_flows_leaked_%"], c="red", s=80, label="Block on first alert")
plt.xlabel("Normal traffic lost (%)  - lower is better")
plt.ylabel("Attack traffic leaked (%)  - lower is better")
plt.title("Security vs disruption trade-off")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("logs/tradeoff.png", dpi=200)
print("Saved logs/tuning.csv and logs/tradeoff.png")