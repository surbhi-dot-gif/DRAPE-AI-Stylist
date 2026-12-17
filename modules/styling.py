import numpy as np
import streamlit as st
from PIL import Image
from modules import wardrobe as w

EVENTS = {"College": "relaxed casual college", "Office": "formal professional office", "Casual": "casual everyday",
          "Wedding": "elegant festive wedding", "Party": "stylish party", "Dinner / Date": "chic dinner date",
          "Travel": "comfortable travel", "Custom occasion": ""}
NEUTRAL = {"black", "white", "grey", "beige", "brown"}

@st.cache_data(show_spinner=False)
def embed_item(file, _embed):
    return _embed(Image.open(w.IMAGES / file).convert("RGB"))

def build(items, event, colour, text_vec, embed, variant=0):
    """Pick one piece per slot: CLIP match + occasion tag + preferred colour + colour harmony."""
    def score(i, chosen):
        s = float(np.dot(embed_item(i["file"], embed), text_vec))
        s += .05 * (event in i["occasions"]) + .04 * (i["colour"] == colour)
        clash = any(i["colour"] not in NEUTRAL and c["colour"] not in NEUTRAL and c["colour"] != i["colour"] for c in chosen)
        return s - .03 * clash

    def pick(cat, chosen):
        ranked = sorted((i for i in items if i["category"] == cat), key=lambda i: score(i, chosen), reverse=True)
        return ranked[variant % len(ranked)] if ranked else None

    has = {i["category"] for i in items}
    use_dress = "Dresses" in has and (not {"Tops", "Bottoms"} <= has or (event in ("Wedding", "Party", "Dinner / Date") and variant % 2 == 0))
    slots = (["Dresses"] if use_dress else ["Tops", "Bottoms"]) + ["Footwear", "Bags", "Accessories"]
    if event in ("Office", "Travel"):
        slots.append("Outerwear")
    chosen, missing = [], []
    for slot in slots:
        item = pick(slot, chosen)
        chosen.append(item) if item else missing.append(slot)
    return chosen, missing

def render(text_embed, image_embed, go):
    st.markdown("## Style an event")
    items = w.load()
    if not items:
        st.info("Add clothes to your wardrobe first.")
        st.button("Go to My Wardrobe", on_click=go, args=("My Wardrobe",))
        return
    event = st.selectbox("Occasion", list(EVENTS))
    custom = st.text_input("Describe your occasion") if event == "Custom occasion" else ""
    a, b, c = st.columns(3)
    colour = a.selectbox("Preferred colour", ["Any"] + w.COLOURS)
    formality = b.selectbox("Formality", ["Any", "relaxed", "smart", "formal"])
    weather = c.selectbox("Weather", ["Any", "hot", "mild", "cold", "rainy"])
    style = st.text_input("Personal style (optional)", placeholder="e.g. minimal")
    left, right = st.columns(2)
    create, again = left.button("Create outfit"), right.button("Try another")
    if create or again:
        if event == "Custom occasion" and not custom.strip():
            st.warning("Describe your occasion to continue.")
            return
        variant = st.session_state.get("variant", 0) + 1 if again else 0
        st.session_state.variant = variant
        words = [EVENTS[event] or custom, style] + [v for v in (formality, weather) if v != "Any"]
        chosen, missing = build(items, event, colour, text_embed(" ".join(words) + " outfit"), image_embed, variant)
        st.session_state.outfit = {"event": custom or event, "ids": [i["id"] for i in chosen], "missing": missing}
    outfit = st.session_state.get("outfit")
    if not outfit:
        return
    chosen = [i for i in items if i["id"] in outfit["ids"]]
    st.markdown(f"### Your look for {outfit['event']}")
    core = {i["category"] for i in chosen}
    if not ("Dresses" in core or {"Tops", "Bottoms"} <= core):
        st.warning("This is not a full outfit yet. Add a dress, or both a top and bottoms.")
    if chosen:
        cols = st.columns(len(chosen))
        for col, i in zip(cols, chosen):
            col.image(str(w.IMAGES / i["file"]), caption=f"{i['name']} ({i['category']})", use_container_width=True)
        st.caption("Chosen by image and text similarity, your tags and simple colour rules. Treat it as a starting point.")
    if outfit["missing"]:
        st.info("Not in your wardrobe yet: " + ", ".join(outfit["missing"]).lower())
    st.button("Complete the look", on_click=go, args=("Complete the Look",))
