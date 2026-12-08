import pandas as pd, plotly.express as px, requests, streamlit as st

API_URL = "http://127.0.0.1:8000"
st.set_page_config(page_title="VeriNews AI", page_icon="📰", layout="wide")
st.title("📰 VeriNews AI — Real-Time Misinformation & Fake News Detector")
st.markdown("NLP credibility engine powered by **TF-IDF N-Grams**, **Stylometric Analysis**, **FastAPI**, and **Token Attribution**.")

REAL_SAMPLE = {
    "title": "Central Bank Holds Benchmark Interest Rates Steady Amid Inflation Data",
    "text": "The monetary policy committee voted unanimously on Wednesday to keep the benchmark lending rate unchanged at 5.25 percent, citing moderating consumer price inflation and steady labor market growth across major sectors according to quarterly economic filings."
}
FAKE_SAMPLE = {
    "title": "SHOCKING!! Secret Government Weather Machine Exposed Before They Delete This!!",
    "text": "SHARE IMMEDIATELY!! Insider leaks prove elites are controlling storms using hidden towers! Mainstream media refuses to report this miracle truth—wake up before it is too late!!!"
}

tab1, tab2 = st.tabs(["🔍 Live Article Credibility Check", "📂 Batch Headline CSV Audit"])

with tab1:
    c1, c2 = st.columns([1, 1.2])
    with c1:
        preset = st.radio("Load Sample Article:", ["Credible News Report", "Sensational Fake News", "Custom Input"], horizontal=True)
        default_title = REAL_SAMPLE["title"] if preset == "Credible News Report" else (FAKE_SAMPLE["title"] if preset == "Sensational Fake News" else "")
        default_text = REAL_SAMPLE["text"] if preset == "Credible News Report" else (FAKE_SAMPLE["text"] if preset == "Sensational Fake News" else "")

        title_in = st.text_input("Headline / Title", value=default_title)
        text_in = st.text_area("Article Body / Claim Text", value=default_text, height=180)
        run_btn = st.button("Analyze Credibility", type="primary", use_container_width=True)

    with c2:
        st.subheader("Credibility Verdict & Linguistic Signals")
        if run_btn:
            if len(text_in.strip()) < 10:
                st.warning("Please enter at least 10 characters of article text.")
            else:
                res = requests.post(f"{API_URL}/analyze", json={"title": title_in, "text": text_in}, timeout=5).json()
                m1, m2, m3 = st.columns(3)
                m1.metric("Fake Probability", f"{res['fake_probability']*100:.2f}%")
                m2.metric("Credibility Score", f"{res['credibility_score']}/100")
                m3.metric("Verdict", res["verdict"])

                if res["is_fake"]:
                    st.error("🚨 High misinformation signals detected.")
                else:
                    st.success("✅ Linguistic and stylometric patterns align with credible reporting.")

                if res["top_linguistic_signals"]:
                    df_sig = pd.DataFrame(res["top_linguistic_signals"])
                    fig = px.bar(df_sig, x="impact", y="phrase", orientation="h", title="Top Influential N-Grams (+ pushes toward Fake, - toward Credible)", color="impact", color_continuous_scale=["#2ecc71", "#e74c3c"])
                    fig.update_layout(yaxis={"categoryorder": "total ascending"}, height=320)
                    st.plotly_chart(fig, use_container_width=True)

with tab2:
    uploaded = st.file_uploader("Upload CSV with a 'text' column", type=["csv"])
    if uploaded and st.button("Audit Batch CSV"):
        df_b = pd.read_csv(uploaded).dropna(subset=["text"]).head(50)
        out = []
        for _, row in df_b.iterrows():
            r = requests.post(f"{API_URL}/analyze", json={"title": str(row.get("title", "")), "text": str(row["text"])}).json()
            out.append({"Snippet": str(row["text"])[:80] + "...", "Fake_Prob": r["fake_probability"], "Verdict": r["verdict"]})
        st.dataframe(pd.DataFrame(out), use_container_width=True)
