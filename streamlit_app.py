"""A read-only reviewer for the Top Picks HTTP endpoint."""
import os
import streamlit as st
from picks_client import lookup

st.set_page_config(page_title="Member top picks", page_icon="🎬", layout="centered")
st.title("Member top picks")
if os.getenv("PICKS_DEMO") == "1":
    st.info("Demo only · Synthetic viewing histories. Try M-10042.")
else:
    st.caption("Viewing history · 17 Aug – 9 Nov 2026")
st.caption("Search by member ID to see 10 recommendations in rank order.")
with st.form("lookup"):
    member = st.text_input("Member ID", placeholder="M-10042", max_chars=30).strip()
    submitted = st.form_submit_button("Get recommendations", type="primary")
if submitted:
    result = lookup(member)
    if result.ms:
        st.caption(f"{member}   ·   latency_ms = {result.ms:.3f} ms")
    if result.error:
        st.error(result.error)
    else:
        st.table([dict(rank=i, title_id=r["title_id"], title_name=r["title_name"],
                       primary_genre=r["primary_genre"], score=f"{r['score']:.6f}")
                  for i, r in enumerate(result.rows, 1)])
