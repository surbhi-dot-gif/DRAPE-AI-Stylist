import json
from pathlib import Path
from urllib.parse import quote_plus
import streamlit as st

FILE = Path(__file__).resolve().parent.parent / "products.json"
FORMAL = {"Office", "Wedding", "Party", "Dinner / Date"}
IDEAS = {"Footwear": ("nude block heels", "white sneakers"), "Bags": ("structured tan handbag", "canvas tote bag"),
         "Accessories": ("minimal gold jewellery", "classic analog watch"), "Outerwear": ("tailored blazer", "denim jacket"),
         "Tops": ("white formal shirt", "cotton t-shirt"), "Bottoms": ("black tailored trousers", "blue jeans")}

def suggestions(event, missing):
    """Owner-supplied products from products.json first; otherwise labelled search ideas."""
    try:
        own = json.loads(FILE.read_text())
    except (OSError, ValueError):
        own = []
    wanted = [c for c in missing if c in IDEAS] or ["Footwear", "Bags", "Accessories"]
    result = []
    for cat in wanted[:3]:
        match = [p for p in own if p.get("category") == cat and event in p.get("events", [event]) and p.get("url")]
        name = IDEAS[cat][0 if event in FORMAL else 1]
        result += match[:2] or [{"name": name.capitalize(), "category": cat, "retailer": "Amazon.in search",
                                "description": "Sample idea, not a specific product.",
                                "url": "https://www.amazon.in/s?k=" + quote_plus("women " + name)}]
    return result

def render():
    outfit = st.session_state.get("outfit")
    st.markdown("## Complete the look")
    if not outfit:
        st.info("Create an outfit in Style an Event to see suggestions for it.")
        return
    st.caption(f"For your {outfit['event']} look")
    items = suggestions(outfit["event"], outfit["missing"])
    for col, p in zip(st.columns(len(items)), items):
        with col.container(border=True):
            if p.get("image"):
                st.image(p["image"], use_container_width=True)
            st.markdown(f"**{p['name']}**")
            st.caption(p.get("description", ""))
            st.caption(" | ".join(x for x in (p.get("price"), p.get("retailer")) if x))
            st.link_button("View product" if p.get("price") else "Browse options", p["url"])
    st.caption("Links may become affiliate links in future. Sample search links earn no commission.")
