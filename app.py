"""PayGuard AI dashboard. Start it with:  streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="PayGuard AI", page_icon=":material/shield:", layout="wide")

page = st.navigation(
    {"PayGuard AI": [
        st.Page("views/overview.py", title="Overview", icon=":material/monitoring:", default=True),
        st.Page("views/investigate.py", title="Investigate", icon=":material/search:"),
        st.Page("views/agent.py", title="Ask the agent", icon=":material/forum:"),
        st.Page("views/network.py", title="Network", icon=":material/hub:"),
        st.Page("views/score.py", title="Score a payment", icon=":material/speed:"),
        st.Page("views/performance.py", title="Model performance", icon=":material/insights:"),
        st.Page("views/data_training.py", title="Data and training", icon=":material/database:"),
    ]}
)
st.sidebar.caption("Fraud detection and investigation on synthetic data")
page.run()
