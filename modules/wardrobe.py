import json, uuid, hashlib, colorsys
from pathlib import Path
import streamlit as st
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent / "data"
IMAGES, DB = ROOT / "wardrobe_images", ROOT / "wardrobe.json"
CATEGORIES = ["Tops", "Bottoms", "Dresses", "Outerwear", "Footwear", "Bags", "Accessories"]
COLOURS = ["black", "white", "grey", "beige", "brown", "red", "orange", "yellow", "green", "blue", "purple", "pink", "multi"]
OCCASIONS = ["College", "Office", "Casual", "Wedding", "Party", "Dinner / Date", "Travel"]
FROM_CLIP = {"Tops": "T-shirt Shirt Blouse Top|Tank Sweater Hoodie", "Bottoms": "Jeans Trousers Shorts Skirt Leggings",
             "Dresses": "Dress Jumpsuit", "Outerwear": "Jacket Coat Blazer", "Footwear": "Sneakers Boots Sandals Heels",
             "Bags": "Handbag Backpack", "Accessories": "Hat Scarf"}

def load():
    try:
        return [i for i in json.loads(DB.read_text()) if (IMAGES / i["file"]).exists()]
    except (OSError, ValueError, KeyError):
        return []

def save(items):
    ROOT.mkdir(exist_ok=True)
    DB.write_text(json.dumps(items, indent=2))

def guess_colour(image):
    w, h = image.size
    r, g, b = image.crop((w//4, h//4, 3*w//4, 3*h//4)).resize((1, 1), Image.BOX).getpixel((0, 0))
    hue, s, v = colorsys.rgb_to_hsv(r/255, g/255, b/255)
    if v < .22: return "black"
    if s < .12: return "white" if v > .75 else "grey"
    d = hue * 360
    if 15 <= d < 50: return "beige" if s < .45 and v > .6 else "brown" if v < .65 else "orange"
    for limit, name in [(15, "red"), (70, "yellow"), (170, "green"), (255, "blue"), (290, "purple"), (345, "pink")]:
        if d < limit: return name
    return "red"

def add(upload, predict):
    data = upload.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    items = load()
    if any(i["hash"] == digest for i in items):
        return f"{upload.name} is already in your wardrobe."
    try:
        image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
        image.thumbnail((900, 900))
    except Exception:
        return f"{upload.name} could not be read. Use a JPG or PNG image."
    label = predict(image)[0][0]
    category = next((c for c, words in FROM_CLIP.items() if label in words.replace("|", " ").split() or (label == "Tank top" and c == "Tops")), "Accessories")
    uid = uuid.uuid4().hex
    IMAGES.mkdir(parents=True, exist_ok=True)
    image.save(IMAGES / f"{uid}.jpg")
    items.append({"id": uid, "file": f"{uid}.jpg", "hash": digest, "name": Path(upload.name).stem[:40],
                  "category": category, "colour": guess_colour(image), "occasions": []})
    save(items)

def render(predict):
    st.markdown("## My wardrobe")
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader("Add clothing photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        submitted = st.form_submit_button("Add to wardrobe")
    if submitted:
        with st.spinner("Sorting your pieces..."):
            for message in filter(None, [add(f, predict) for f in files]):
                st.warning(message)
    items = load()
    if not items:
        st.info("Your wardrobe is empty. Add a few photos above, one piece per photo.")
        return
    a, b, c = st.columns(3)
    cat = a.selectbox("Category", ["All"] + CATEGORIES)
    col = b.selectbox("Colour", ["All"] + COLOURS)
    occ = c.selectbox("Occasion", ["All"] + OCCASIONS)
    shown = [i for i in items if cat in ("All", i["category"]) and col in ("All", i["colour"])
             and (occ == "All" or occ in i["occasions"])]
    if not shown:
        st.info("No pieces match these filters.")
    grid = st.columns(3)
    for n, item in enumerate(shown):
        with grid[n % 3].container(border=True):
            st.image(str(IMAGES / item["file"]), use_container_width=True)
            st.caption(f"{item['name']} | {item['category']} | {item['colour']}")
            with st.expander("Edit"):
                k = item["id"]
                new = {"name": st.text_input("Name", item["name"], key="n" + k),
                       "category": st.selectbox("Category", CATEGORIES, CATEGORIES.index(item["category"]), key="c" + k),
                       "colour": st.selectbox("Colour", COLOURS, COLOURS.index(item["colour"]), key="o" + k),
                       "occasions": st.multiselect("Occasions", OCCASIONS, item["occasions"], key="t" + k)}
                if st.button("Save changes", key="s" + k):
                    item.update(new); save(items); st.rerun()
                if st.button("Remove item", key="d" + k):
                    save([i for i in items if i["id"] != k])
                    (IMAGES / item["file"]).unlink(missing_ok=True)
                    st.rerun()
