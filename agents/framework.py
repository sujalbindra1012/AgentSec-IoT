import pandas as pd, numpy as np, joblib, sqlite3, time, os, psutil

SEVERITY = {"Benign": 0.0, "Mirai": 0.9, "Gafgyt": 0.9, "DarkNexus": 0.9, "Tsunami": 0.7, "Generic": 0.5}
ALPHA, BETA = 0.30, 0.01

class MonitoringAgent:
    def __init__(self, path, feats, median, classes):
        s = pd.read_parquet(path)
        s = s.sample(frac=1, random_state=42).reset_index(drop=True)
        self.device = s["Hash"].values
        self.truth = s["MalwareFamily"].values
        self.X = s[feats].fillna(median)
        self.p_bad = s["p_bad"].values
        self.fam_p = s[["prob_" + c for c in classes]].values

class AnalysisAgent:
    def __init__(self, m):
        self.m = m
    def analyse(self, mon):
        t = time.perf_counter()
        iso_flag = self.m["iso"].predict(mon.X) == -1
        p_bad = mon.p_bad
        classes = np.array(self.m["classes"])
        fam = classes[mon.fam_p.argmax(1)]
        fam = np.where(mon.fam_p.max(1) < 0.6, "Unknown", fam)
        sev = np.array([SEVERITY.get(f, 0.8) for f in fam])
        alert = (iso_flag & (p_bad > 0.5)) | (p_bad > 0.95)
        sev = np.where(alert, np.maximum(sev, 0.5), sev)
        ms = (time.perf_counter() - t) * 1000 / len(mon.X) + self.m["lgb_ms"]
        return alert, p_bad, sev, fam, ms

def action_for(trust):
    if trust >= 0.8:
        return "allow"
    if trust >= 0.6:
        return "monitor"
    if trust >= 0.4:
        return "throttle"
    if trust >= 0.2:
        return "block"
    return "quarantine"

class VerificationAgent:
    def __init__(self, db):
        self.con = sqlite3.connect(db)
        self.con.execute("CREATE TABLE IF NOT EXISTS incidents (mode TEXT, step INT, device TEXT, true_family TEXT, "
                         "pred_family TEXT, p_bad REAL, severity REAL, trust REAL, action TEXT, reason TEXT)")
    def log(self, *row):
        self.con.execute("INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?,?,?)", row)
    def verify(self, leaked_after_block):
        return sum(1 for v in leaked_after_block.values() if v == 0), len(leaked_after_block)

def run(mode, mon, res, ver):
    alert, p_bad, sev, fam, analysis_ms = res
    trust, state, tick = {}, {}, {}
    passed, dropped, first_block, leaked_after = {}, {}, {}, {}
    t0 = time.perf_counter()
    for i in range(len(mon.device)):
        d = mon.device[i]
        trust.setdefault(d, 1.0)
        state.setdefault(d, "allow")
        tick[d] = tick.get(d, 0) + 1
        st = state[d]
        if st in ("block", "quarantine") or (st == "throttle" and tick[d] % 2 == 0):
            dropped[d] = dropped.get(d, 0) + 1
            continue
        passed[d] = passed.get(d, 0) + 1
        if d in first_block:
            leaked_after[d] += 1
        new = st
        if mode == "detect_only":
            if alert[i]:
                new = "alert"
        elif mode == "block_on_alert":
            if alert[i]:
                new = "block"
        else:
            if alert[i]:
                trust[d] = trust[d] - ALPHA * sev[i] * p_bad[i]
            else:
                trust[d] = min(1.0, trust[d] + BETA)
            new = action_for(trust[d])
        if new != st:
            state[d] = new
            reason = f"alert={bool(alert[i])} p_bad={p_bad[i]:.2f} family={fam[i]}"
            ver.log(mode, i, d, mon.truth[i], fam[i], float(p_bad[i]), float(sev[i]), trust[d], new, reason)
            if new in ("block", "quarantine") and d not in first_block:
                first_block[d] = passed[d]
                leaked_after[d] = 0
    decide_us = (time.perf_counter() - t0) * 1e6 / len(mon.device)

    dev_truth = pd.Series(mon.truth, index=mon.device).groupby(level=0).first()
    mal = set(dev_truth[dev_truth != "Benign"].index)
    ben = set(dev_truth[dev_truth == "Benign"].index)
    isolated = set(first_block)
    def total(dct, idx):
        return sum(dct.get(x, 0) for x in idx)
    ok, n = ver.verify(leaked_after)
    return {
        "mode": mode,
        "malicious_devices_isolated_%": round(100 * len(isolated & mal) / len(mal), 2),
        "benign_devices_wrongly_blocked_%": round(100 * len(isolated & ben) / len(ben), 2),
        "malicious_flows_leaked_%": round(100 * total(passed, mal) / (total(passed, mal) + total(dropped, mal)), 2),
        "benign_flows_lost_%": round(100 * total(dropped, ben) / (total(passed, ben) + total(dropped, ben)), 2),
        "avg_flows_before_isolation": round(float(np.mean(list(first_block.values()))), 2) if first_block else None,
        "blocks_verified": f"{ok}/{n}",
        "analysis_ms_per_flow": round(analysis_ms, 4),
        "decision_us_per_flow": round(decide_us, 2),
    }

if __name__ == "__main__":
    m = joblib.load("models/models.pkl")
    if os.path.exists("logs/incidents.db"):
        os.remove("logs/incidents.db")
    mon = MonitoringAgent("data/test_stream.parquet", m["feats"], m["median"], m["classes"])
    res = AnalysisAgent(m).analyse(mon)
    ver = VerificationAgent("logs/incidents.db")
    rows = [run(mode, mon, res, ver) for mode in ("detect_only", "block_on_alert", "trust_graded")]
    ver.con.commit()
    out = pd.DataFrame(rows).set_index("mode").T
    out.to_csv("logs/results.csv")
    pd.set_option("display.width", 200)
    print(out)
    print("\nRAM used:", round(psutil.Process().memory_info().rss / 1e6, 1), "MB")
    print("Saved logs/results.csv and logs/incidents.db")