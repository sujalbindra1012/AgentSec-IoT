import pandas as pd, numpy as np, time
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import lightgbm as lgb

SEVERITY = {"Benign": 0.0, "Mirai": 0.9, "Gafgyt": 0.9, "DarkNexus": 0.9, "Tsunami": 0.7, "Generic": 0.5}
ALPHA, BETA = 0.30, 0.01
SEEDS = [42, 7, 21, 100, 2024]

def graded(t):
    if t >= 0.8: return "allow"
    if t >= 0.6: return "monitor"
    if t >= 0.4: return "throttle"
    if t >= 0.2: return "block"
    return "quarantine"

def no_throttle(t):
    return "allow" if t >= 0.4 else "block"

def simulate(device, is_mal_dev, alert, sev, conf, policy):
    trust, state, tick, passed, dropped, blocked = {}, {}, {}, {}, {}, set()
    for i in range(len(device)):
        d = device[i]
        st = state.get(d, "allow")
        tick[d] = tick.get(d, 0) + 1
        if st in ("block", "quarantine") or (st == "throttle" and tick[d] % 2 == 0):
            dropped[d] = dropped.get(d, 0) + 1
            continue
        passed[d] = passed.get(d, 0) + 1
        if policy == "none":
            continue
        if policy == "block":
            if alert[i]:
                state[d] = "block"; blocked.add(d)
            continue
        t = trust.get(d, 1.0)
        t = t - ALPHA * sev[i] * conf[i] if alert[i] else min(1.0, t + BETA)
        trust[d] = t
        state[d] = policy(t)
        if state[d] in ("block", "quarantine"):
            blocked.add(d)
    mal = {d for d, v in is_mal_dev.items() if v}
    ben = {d for d, v in is_mal_dev.items() if not v}
    tot = lambda dct, s: sum(dct.get(x, 0) for x in s)
    return {
        "mal_isolated_%": 100 * len(blocked & mal) / len(mal),
        "ben_wrongly_blocked_%": 100 * len(blocked & ben) / len(ben),
        "mal_traffic_leaked_%": 100 * tot(passed, mal) / (tot(passed, mal) + tot(dropped, mal)),
        "ben_traffic_lost_%": 100 * tot(dropped, ben) / (tot(passed, ben) + tot(dropped, ben)),
    }

def det_metrics(y, p):
    return {"acc": 100 * accuracy_score(y, p), "prec": 100 * precision_score(y, p),
            "rec": 100 * recall_score(y, p), "f1": 100 * f1_score(y, p),
            "fpr": 100 * ((p == 1) & (y == 0)).sum() / (y == 0).sum()}

df = pd.read_parquet("data/arm_pcap_data.parquet")
df = df[~df["MalwareFamily"].isin(["Unknown", "Agent"])]
df = df.replace([np.inf, -np.inf], np.nan)
feats = [c for c in df.columns if c not in ("Hash", "MalwareFamily", "Arch")]
df = df.drop_duplicates(subset=feats + ["MalwareFamily"])
df["Hash"] = df["Hash"].fillna(pd.Series("nohash_" + df.index.astype(str), index=df.index))
le = LabelEncoder().fit(df["MalwareFamily"])

resp_rows, det_rows = [], []
for seed in SEEDS:
    t0 = time.time()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr, te = next(sgkf.split(df, df["MalwareFamily"], groups=df["Hash"]))
    train, test = df.iloc[tr], df.iloc[te]
    med = train[feats].median()
    Xtr, Xte = train[feats].fillna(med), test[feats].fillna(med)
    is_ben_tr = (train["MalwareFamily"] == "Benign").values

    bin_clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=seed, verbose=-1)
    bin_clf.fit(Xtr, (~is_ben_tr).astype(int))
    p_bad = bin_clf.predict_proba(Xte)[:, 1]
    clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=seed, verbose=-1)
    clf.fit(Xtr, le.transform(train["MalwareFamily"]))
    fam_p = clf.predict_proba(Xte)
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=seed).fit(Xtr[is_ben_tr])
    iso_flag = iso.predict(Xte) == -1

    # shuffle flows so devices are mixed like a live network
    perm = np.random.RandomState(seed).permutation(len(test))
    device = test["Hash"].values[perm]
    truth = test["MalwareFamily"].values[perm]
    p_bad, fam_p, iso_flag = p_bad[perm], fam_p[perm], iso_flag[perm]
    Xs = Xte.iloc[perm]
    y = (truth != "Benign").astype(int)
    is_mal_dev = pd.Series(y, index=device).groupby(level=0).first().astype(bool).to_dict()

    fam = le.classes_[fam_p.argmax(1)]
    fam = np.where(fam_p.max(1) < 0.6, "Unknown", fam)
    sev_base = np.array([SEVERITY.get(f, 0.8) for f in fam])
    rate_thr = train.loc[is_ben_tr, "Rate"].quantile(0.99)
    alerts = {
        "combined": (iso_flag & (p_bad > 0.5)) | (p_bad > 0.95),
        "B_only": p_bad > 0.5,
        "C_only": iso_flag,
        "rule": ((Xs["Telnet"] > 0) | (Xs["Rate"] > rate_thr)).values,
    }
    for k, a in alerts.items():
        r = det_metrics(y, a.astype(int)); r.update(detector=k, seed=seed); det_rows.append(r)
    sev = lambda a: np.where(a, np.maximum(sev_base, 0.5), sev_base)
    ones = np.ones(len(y))
    exps = {
        "1_detect_only": (alerts["combined"], ones, "none"),
        "2_rule_based_block": (alerts["rule"], ones, "block"),
        "3_block_on_alert": (alerts["combined"], ones, "block"),
        "4_OURS_trust_graded": (alerts["combined"], p_bad, graded),
        "5_ablation_B_only": (alerts["B_only"], p_bad, graded),
        "6_ablation_C_only": (alerts["C_only"], ones, graded),
        "7_ablation_no_throttle": (alerts["combined"], p_bad, no_throttle),
    }
    for name, (a, conf, pol) in exps.items():
        r = simulate(device, is_mal_dev, a, sev(a), conf, pol); r.update(method=name, seed=seed); resp_rows.append(r)
    print(f"Seed {seed} done in {time.time() - t0:.0f}s")

def summary(rows, key):
    d = pd.DataFrame(rows).drop(columns="seed")
    g = d.groupby(key)
    return g.mean().round(2).astype(str) + " ± " + g.std().round(2).astype(str)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print("\n=== DETECTION (mean ± std over 5 runs) ===")
det = summary(det_rows, "detector"); print(det)
print("\n=== RESPONSE (mean ± std over 5 runs) ===")
resp = summary(resp_rows, "method"); print(resp)
det.to_csv("logs/final_detection.csv"); resp.to_csv("logs/final_response.csv")
print("\nSaved logs/final_detection.csv and logs/final_response.csv")