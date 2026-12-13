import sqlite3, pandas as pd, streamlit as st

st.set_page_config(page_title="AgentSec-IoT", layout="wide")
st.title("AgentSec-IoT: Trust-Aware Security Dashboard")

con = sqlite3.connect("logs/incidents.db")
df = pd.read_sql("SELECT * FROM incidents", con)
mode = st.selectbox("Response method", df["mode"].unique(), index=len(df["mode"].unique()) - 1)
d = df[df["mode"] == mode]

res = pd.read_csv("logs/results.csv", index_col=0)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Bad devices isolated", f'{res.loc["malicious_devices_isolated_%", mode]}%')
c2.metric("Normal devices wrongly blocked", f'{res.loc["benign_devices_wrongly_blocked_%", mode]}%')
c3.metric("Attack traffic leaked", f'{res.loc["malicious_flows_leaked_%", mode]}%')
c4.metric("Blocks verified", res.loc["blocks_verified", mode])

st.subheader("Actions taken")
st.bar_chart(d["action"].value_counts())

st.subheader("Latest state of each device")
last = d.sort_values("step").groupby("device").last().reset_index()
last["device"] = last["device"].str[:12]
st.dataframe(last[["device", "true_family", "pred_family", "trust", "action", "reason"]]
             .sort_values("trust"), use_container_width=True)

st.subheader("Full audit log (why each decision was made)")
st.dataframe(d.tail(500), use_container_width=True)

st.subheader("Trade-off graph")
st.image("logs/tradeoff.png")