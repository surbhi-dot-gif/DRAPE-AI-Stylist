
from pathlib import Path
from io import BytesIO
import zipfile
import colorsys

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from sklearn.cluster import KMeans

from modules import wardrobe, styling, products


# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="DRAPE | AI Fashion Assistant",
    page_icon="👗",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_ZIP = PROJECT_DIR / "images_subset.zip"
DATA_DIR = PROJECT_DIR / "processed"

EMBEDDING_FILE = DATA_DIR / "image_embeddings.npy"
METADATA_FILE = DATA_DIR / "image_metadata.csv"

MODEL_NAME = "openai/clip-vit-base-patch32"

DEVICE = torch.device("cpu")


# =========================================================
# 2. FASHION CATEGORIES
# =========================================================

FASHION_CATEGORIES = [
    "T-shirt", "Shirt", "Blouse", "Top", "Tank top",
    "Sweater", "Hoodie", "Jacket", "Coat", "Blazer",
    "Jeans", "Trousers", "Shorts", "Skirt", "Dress",
    "Jumpsuit", "Leggings", "Sneakers", "Boots",
    "Sandals", "Heels", "Handbag", "Backpack",
    "Hat", "Scarf"
]


# =========================================================
# 3. COMPLETE-THE-LOOK RULES
# =========================================================

OUTFIT_RULES = {
    "T-shirt": {
        "Bottomwear": "casual jeans or trousers",
        "Footwear": "casual sneakers",
        "Accessory": "a stylish everyday handbag"
    },

    "Shirt": {
        "Bottomwear": "well-fitted trousers or jeans",
        "Footwear": "smart casual shoes",
        "Accessory": "a minimalist handbag"
    },

    "Blouse": {
        "Bottomwear": "elegant trousers or a skirt",
        "Footwear": "stylish heels or flats",
        "Accessory": "an elegant handbag"
    },

    "Top": {
        "Bottomwear": "fashionable jeans or a skirt",
        "Footwear": "casual sneakers or sandals",
        "Accessory": "a complementary handbag"
    },

    "Dress": {
        "Footwear": "stylish heels or sandals",
        "Accessory": "a matching handbag"
    },

    "Sweater": {
        "Bottomwear": "jeans or tailored trousers",
        "Footwear": "ankle boots or sneakers",
        "Accessory": "a casual handbag"
    },

    "Jacket": {
        "Bottomwear": "casual jeans or trousers",
        "Footwear": "boots or sneakers",
        "Accessory": "a stylish backpack"
    },

    "Jeans": {
        "Topwear": "a stylish shirt or casual top",
        "Footwear": "sneakers or sandals",
        "Accessory": "a complementary handbag"
    },

    "Trousers": {
        "Topwear": "a blouse or fitted shirt",
        "Footwear": "heels or loafers",
        "Accessory": "a minimalist handbag"
    },

    "Skirt": {
        "Topwear": "a stylish blouse or fitted top",
        "Footwear": "heels or sandals",
        "Accessory": "a complementary handbag"
    }
}


# =========================================================
# 4. LOAD MODEL AND SAVED DATA
# =========================================================

@st.cache_resource
def load_resources():

    required_files = [
        IMAGE_ZIP,
        EMBEDDING_FILE,
        METADATA_FILE
    ]

    missing_files = [
        str(path) for path in required_files
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required project files are missing:\n"
            + "\n".join(missing_files)
        )

    processor = CLIPProcessor.from_pretrained(
    MODEL_NAME,
    use_fast=False
)

    model = CLIPModel.from_pretrained(MODEL_NAME)
    model.to(DEVICE)
    model.eval()

    embeddings = np.load(EMBEDDING_FILE)
    metadata = pd.read_csv(METADATA_FILE)

    if len(embeddings) != len(metadata):
        raise ValueError(
            "Embedding count does not match metadata rows."
        )

    return processor, model, embeddings, metadata


processor, model, image_embeddings, metadata = load_resources()


# =========================================================
# 5. LOAD IMAGES FROM ZIP ARCHIVE
# =========================================================

@st.cache_data
def load_dataset_image(image_path):

    with zipfile.ZipFile(IMAGE_ZIP, "r") as archive:

        with archive.open(image_path) as image_file:

            image = Image.open(image_file).convert("RGB")

            return image.copy()


# =========================================================
# 6. GENERATE TEXT EMBEDDINGS
# =========================================================

def generate_text_embedding(text):

    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    with torch.inference_mode():

        text_outputs = model.text_model(
            input_ids=inputs["input_ids"].to(DEVICE),
            attention_mask=inputs["attention_mask"].to(DEVICE)
        )

        embedding = model.text_projection(
            text_outputs.pooler_output
        )

        embedding = F.normalize(
            embedding,
            p=2,
            dim=-1
        )

    return embedding.cpu().numpy()[0]


# =========================================================
# 7. GENERATE IMAGE EMBEDDINGS
# =========================================================

def generate_image_embedding(image):

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.inference_mode():

        vision_outputs = model.vision_model(
            pixel_values=inputs["pixel_values"].to(DEVICE)
        )

        embedding = model.visual_projection(
            vision_outputs.pooler_output
        )

        embedding = F.normalize(
            embedding,
            p=2,
            dim=-1
        )

    return embedding.cpu().numpy()[0]


# =========================================================
# 8. RETRIEVE SIMILAR FASHION ITEMS
# =========================================================

def retrieve_items(query_embedding, top_k=5):

    similarities = image_embeddings @ query_embedding

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = metadata.iloc[top_indices].copy()

    results["similarity_score"] = similarities[top_indices]

    return results


def search_by_text(query, top_k=6):

    query_embedding = generate_text_embedding(query)

    return retrieve_items(query_embedding, top_k)


def search_by_image(image, top_k=6):

    query_embedding = generate_image_embedding(image)

    return retrieve_items(query_embedding, top_k)


# =========================================================
# 9. ZERO-SHOT CATEGORY PREDICTION
# =========================================================

def predict_fashion_category(image):

    prompts = [
        f"a clear product photograph of a {category} clothing item"
        for category in FASHION_CATEGORIES
    ]

    image_inputs = processor(
        images=image,
        return_tensors="pt"
    )

    text_inputs = processor(
        text=prompts,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    with torch.inference_mode():

        vision_outputs = model.vision_model(
            pixel_values=image_inputs["pixel_values"].to(DEVICE)
        )

        image_features = model.visual_projection(
            vision_outputs.pooler_output
        )

        text_outputs = model.text_model(
            input_ids=text_inputs["input_ids"].to(DEVICE),
            attention_mask=text_inputs["attention_mask"].to(DEVICE)
        )

        text_features = model.text_projection(
            text_outputs.pooler_output
        )

        image_features = F.normalize(
            image_features,
            p=2,
            dim=-1
        )

        text_features = F.normalize(
            text_features,
            p=2,
            dim=-1
        )

        similarities = image_features @ text_features.T

        probabilities = similarities.softmax(dim=-1)[0]

    top_indices = probabilities.argsort(descending=True)[:5]

    predictions = [
        (
            FASHION_CATEGORIES[i],
            float(probabilities[i].item() * 100)
        )
        for i in top_indices
    ]

    return predictions


# =========================================================
# 10. DOMINANT COLOUR EXTRACTION
# =========================================================

def extract_dominant_colors(image, n_colors=5):

    image = image.convert("RGB")
    image.thumbnail((150, 150))

    pixels = np.asarray(image).reshape(-1, 3)

    kmeans = KMeans(
        n_clusters=n_colors,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(pixels)

    colors = kmeans.cluster_centers_.astype(int)

    counts = np.bincount(labels)

    order = np.argsort(counts)[::-1]

    colors = colors[order]

    percentages = (
        counts[order] / counts.sum()
    ) * 100

    return colors, percentages


# =========================================================
# 11. COLOUR HARMONY GENERATION
# =========================================================

def generate_color_harmony(rgb):

    r, g, b = rgb / 255.0

    h, s, v = colorsys.rgb_to_hsv(r, g, b)

    harmony_rules = {

        "Complementary": [
            (h + 0.5) % 1
        ],

        "Analogous": [
            (h - 0.0833) % 1,
            (h + 0.0833) % 1
        ],

        "Triadic": [
            (h + 1/3) % 1,
            (h + 2/3) % 1
        ]
    }

    output = {}

    for name, hues in harmony_rules.items():

        output[name] = []

        for new_hue in hues:

            new_rgb = colorsys.hsv_to_rgb(
                new_hue, s, v
            )

            new_rgb = tuple(
                int(value * 255)
                for value in new_rgb
            )

            output[name].append(new_rgb)

    return output


# =========================================================
# 12. DISPLAY HELPERS
# =========================================================

def display_results(results):
    """Display retrieved fashion items in a clean editorial grid."""
    if results.empty:
        st.info("No matching fashion items found. Try another description.")
        return

    columns = st.columns(3, gap="large")

    for index, (_, row) in enumerate(results.iterrows()):
        with columns[index % 3]:
            try:
                image = load_dataset_image(row["image_path"])
                with st.container(border=True):
                    st.image(image, use_container_width=True)
                    st.caption("DISCOVERED PIECE")
            except Exception:
                st.warning("This item could not be displayed.")


def display_predictions(predictions):
    st.markdown("#### Possible categories")
    cols = st.columns(min(5, len(predictions)))
    for col, (category, score) in zip(cols, predictions):
        with col:
            with st.container(border=True):
                st.markdown(f"**{category}**")
                st.caption(f"{score:.1f}% relative score")


def display_color_palette(image):
    colors, percentages = extract_dominant_colors(image)

    st.markdown("#### The colours in your piece")
    columns = st.columns(len(colors), gap="small")

    for column, rgb, percentage in zip(columns, colors, percentages):
        hex_color = "#{:02x}{:02x}{:02x}".format(*rgb)
        with column:
            st.markdown(
                f"""
                <div style="
                    background:{hex_color};
                    height:82px;
                    border-radius:12px;
                    border:1px solid rgba(35,26,43,.12);
                    margin-bottom:8px;">
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(hex_color.upper())
            st.caption(f"{percentage:.1f}%")

    st.markdown("#### Explore colour combinations")
    harmony = generate_color_harmony(colors[0])

    for name, suggestions in harmony.items():
        st.markdown(f"**{name}**")
        columns = st.columns(len(suggestions), gap="small")
        for column, rgb in zip(columns, suggestions):
            hex_color = "#{:02x}{:02x}{:02x}".format(*rgb)
            with column:
                st.markdown(
                    f"""
                    <div style="
                        background:{hex_color};
                        height:58px;
                        border-radius:10px;
                        border:1px solid rgba(35,26,43,.12);
                        margin-bottom:6px;">
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(hex_color.upper())

    st.caption(
        "Colour suggestions are generated using HSV colour-harmony rules "
        "and are intended as optional styling inspiration."
    )


# =========================================================
# 13. APPLICATION DESIGN
# =========================================================

st.markdown(
    """
    <style>
    :root {
        --drape-bg: #FBF8FC;
        --drape-paper: #FFFFFF;
        --drape-ink: #231A2B;
        --drape-muted: #6F6577;
        --drape-sage: #C2257A;
        --drape-line: #EADFEF;
    }

    .stApp {
        background: var(--drape-bg);
        color: var(--drape-ink);
    }

    [data-testid="stHeader"] {
        background: rgba(251,248,252,.9);
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1160px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: var(--drape-ink);
        letter-spacing: -0.035em;
    }

    h1, h2 {
        font-family: Georgia, "Times New Roman", serif;
        font-weight: 500;
    }

    p, label, .stCaption, [data-testid="stMarkdownContainer"] {
        color: var(--drape-ink);
    }

    .drape-wordmark {
        font-family: Georgia, "Times New Roman", serif;
        font-size: 1.45rem;
        letter-spacing: .22em;
        font-weight: 600;
        color: var(--drape-ink);
    }

    .drape-kicker {
        color: var(--drape-sage);
        font-size: .70rem;
        font-weight: 700;
        letter-spacing: .19em;
        text-transform: uppercase;
    }

    .drape-hero {
        padding: 3.1rem 0 2.2rem 0;
        max-width: 780px;
    }

    .drape-hero-title {
        font-family: Georgia, "Times New Roman", serif;
        font-size: clamp(2.6rem, 6vw, 4.6rem);
        line-height: 1.04;
        letter-spacing: -.055em;
        color: var(--drape-ink);
        margin: .65rem 0 1rem 0;
    }

    .drape-hero-copy {
        color: var(--drape-muted);
        font-size: 1.02rem;
        line-height: 1.75;
        max-width: 600px;
    }

    .drape-section-note {
        color: var(--drape-muted);
        line-height: 1.65;
        margin-top: -.35rem;
        margin-bottom: 1.2rem;
    }

    div[data-testid="stRadio"] > div {
        gap: .55rem;
    }

    div[data-testid="stRadio"] label {
        background: rgba(255,254,252,.72);
        border: 1px solid var(--drape-line);
        border-radius: 999px;
        padding: .45rem 1rem;
    }

    div[data-testid="stRadio"] label:has(input:checked) {
        background: var(--drape-ink);
        border-color: var(--drape-ink);
        color: white;
    }

    div[data-testid="stRadio"] label:has(input:checked) p {
        color: white !important;
    }

   /* Text input and textarea styling */
.stTextInput input,
.stTextArea textarea,
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    background-color: #FFFFFF !important;
    color: #231A2B !important;
    -webkit-text-fill-color: #231A2B !important;
    caret-color: #231A2B !important;
    border: 1px solid #D9C9E0 !important;
    border-radius: 12px !important;
    min-height: 3.1rem;
}

/* Placeholder text */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder,
[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder {
    color: #8B7F93 !important;
    -webkit-text-fill-color: #8B7F93 !important;
    opacity: 1 !important;
}

/* Focus state */
.stTextInput input:focus,
.stTextArea textarea:focus,
[data-baseweb="input"] input:focus,
[data-baseweb="textarea"] textarea:focus {
    border-color: #C2257A !important;
    box-shadow: 0 0 0 1px #C2257A !important;
}

    div[data-testid="stFileUploader"] {
        background: var(--drape-paper);
        border: 1px dashed #D9A8C6;
        border-radius: 14px;
        padding: .7rem;
    }

    /* All buttons: one visible style */
    .stButton > button, [data-testid="stFormSubmitButton"] > button,
    [data-testid^="stBaseButton"], a[data-testid^="stBaseLinkButton"] {
        background: linear-gradient(90deg, #A8165F, #E8358F) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 999px !important;
        min-height: 2.8rem;
        padding: .6rem 1.5rem !important;
        font-weight: 600;
        box-shadow: 0 4px 14px rgba(194,37,122,.28);
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button p, [data-testid="stFormSubmitButton"] p,
    [data-testid^="stBaseButton"] p, a[data-testid^="stBaseLinkButton"] p {
        color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
    }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover,
    [data-testid^="stBaseButton"]:hover, a[data-testid^="stBaseLinkButton"]:hover {
        background: linear-gradient(90deg, #8E1250, #C2257A) !important;
        box-shadow: 0 6px 18px rgba(194,37,122,.4);
        transform: translateY(-1px);
    }
    .stButton > button:focus-visible, [data-testid^="stBaseButton"]:focus-visible {
        outline: 3px solid #1F8A6B !important; outline-offset: 2px;
    }

    .drape-hero {
        background: linear-gradient(135deg, #8E1250 0%, #C2257A 55%, #E8358F 100%);
        border-radius: 28px 120px 28px 120px;
        padding: 3.2rem 3rem !important;
        max-width: none !important;
        margin-bottom: 1.5rem;
    }
    .drape-hero-title, .drape-hero-copy { color: #FFFFFF !important; }
    .drape-hero-copy { opacity: .92; }

    [data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid var(--drape-line);
        border-left: 5px solid #1F8A6B; border-radius: 14px; padding: .9rem 1.1rem;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--drape-paper);
        border-color: var(--drape-line);
        border-radius: 15px;
    }

    [data-testid="stImage"] img {
        border-radius: 10px;
    }

    hr {
        border-color: var(--drape-line);
    }

    .drape-footer {
        color: var(--drape-muted);
        text-align: center;
        font-size: .82rem;
        line-height: 1.8;
        padding: 1.4rem 0 .5rem 0;
    }

    @media (max-width: 640px) {
        [data-testid="stMainBlockContainer"] {
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .drape-hero {
            padding-top: 2rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 14. HEADER AND NAVIGATION
# =========================================================

header_left, header_right = st.columns([3, 1])

with header_left:
    st.markdown('<div class="drape-wordmark">DRAPE</div>', unsafe_allow_html=True)

with header_right:
    st.markdown(
        '<div style="text-align:right;padding-top:.45rem;color:#6F6577;'
        'font-size:.78rem;letter-spacing:.08em;">AI STYLE COMPANION</div>',
        unsafe_allow_html=True,
    )

def go(page):
    st.session_state.main_navigation = page


active_section = st.radio(
    "Explore DRAPE",
    ["Home", "My Wardrobe", "Style an Event", "Complete the Look", "Discover", "Colour Studio"],
    horizontal=True, label_visibility="collapsed", key="main_navigation",
)

if active_section == "Home":
    st.markdown(
        '<div class="drape-hero"><div class="drape-hero-title">Style begins with what you own.</div>'
        '<div class="drape-hero-copy">Your personal AI wardrobe assistant. Organise your closet, '
        'discover outfits for every occasion, and complete your look.</div></div>',
        unsafe_allow_html=True,
    )
    owned = wardrobe.load()
    one, two = st.columns(2)
    one.metric("Pieces in your wardrobe", len(owned))
    two.metric("Categories covered", len({i["category"] for i in owned}))
    for col, (label, page) in zip(st.columns(3), [
        ("Organise my wardrobe", "My Wardrobe"), ("Style an event", "Style an Event"),
        ("Explore recommendations", "Complete the Look")]):
        col.button(label, on_click=go, args=(page,), use_container_width=True)

# =========================================================
# 15. DISCOVER
# =========================================================

if active_section == "My Wardrobe":
    wardrobe.render(predict_fashion_category)

elif active_section == "Style an Event":
    styling.render(generate_text_embedding, generate_image_embedding, go)

elif active_section == "Discover":

    st.markdown("## Find pieces that feel like you")
    st.markdown(
        '<div class="drape-section-note">Search with words or use an image '
        'to find visually similar fashion pieces.</div>',
        unsafe_allow_html=True,
    )

    search_mode = st.radio(
        "Discovery method",
        ["Describe an item", "Search with an image"],
        horizontal=True,
        label_visibility="collapsed",
        key="discovery_mode",
    )

    if search_mode == "Describe an item":
        query = st.text_input(
            "Describe the piece",
            placeholder="e.g. relaxed-fit beige linen trousers",
            label_visibility="collapsed",
        )

        if st.button("Explore pieces", use_container_width=False):
            if not query.strip():
                st.warning("Add a short description to begin.")
            else:
                with st.spinner("Finding pieces for you..."):
                    results = search_by_text(query, top_k=6)
                st.markdown("### Pieces to explore")
                display_results(results)

    else:
        uploaded_image = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"],
            key="discovery_upload",
            label_visibility="collapsed",
        )

        if uploaded_image:
            image = Image.open(uploaded_image).convert("RGB")
            preview_col, action_col = st.columns([1, 2], gap="large")

            with preview_col:
                st.image(image, caption="Your reference image", use_container_width=True)

            with action_col:
                st.markdown("#### Find a similar look")
                st.markdown(
                    '<div class="drape-section-note">DRAPE will compare your '
                    'image with the fashion gallery.</div>',
                    unsafe_allow_html=True,
                )

                if st.button("Analyse image", use_container_width=True):
                    with st.spinner("Understanding your image..."):
                        predictions = predict_fashion_category(image)
                        results = search_by_image(image, top_k=6)

                    display_predictions(predictions)
                    st.markdown("### Similar pieces")
                    display_results(results)


# =========================================================
# 16. COMPLETE THE LOOK
# =========================================================

elif active_section == "Complete the Look":

    products.render()
    st.divider()
    st.markdown("### Or build around a single piece")
    st.markdown(
        '<div class="drape-section-note">Upload one clothing item and explore '
        'complementary pieces to bring an outfit together.</div>',
        unsafe_allow_html=True,
    )

    outfit_upload = st.file_uploader(
        "Choose a clothing image",
        type=["jpg", "jpeg", "png"],
        key="outfit_upload",
        label_visibility="collapsed",
    )

    if outfit_upload:
        outfit_image = Image.open(outfit_upload).convert("RGB")
        preview_col, action_col = st.columns([1, 2], gap="large")

        with preview_col:
            st.image(outfit_image, caption="Your selected piece", use_container_width=True)

        with action_col:
            st.markdown("#### Let's style it")
            st.markdown(
                "<div class='drape-section-note'>We'll identify the likely "
                'category and look for complementary pieces.</div>',
                unsafe_allow_html=True,
            )

            if st.button("Create outfit ideas", use_container_width=True):
                with st.spinner("Understanding your fashion item..."):
                    predictions = predict_fashion_category(outfit_image)
                    main_category = predictions[0][0]

                st.markdown(f"**Identified as:** {main_category}")

                if main_category not in OUTFIT_RULES:
                    st.info("Outfit suggestions are not yet available for this category.")
                else:
                    recommendations = OUTFIT_RULES[main_category]
                    st.markdown("### Pieces to complete your look")

                    for item_type, prompt in recommendations.items():
                        st.markdown(f"#### {item_type}")
                        st.caption(prompt)

                        with st.spinner(f"Finding {item_type.lower()}..."):
                            results = search_by_text(prompt, top_k=3)

                        display_results(results)

                st.caption(
                    "Suggestions combine CLIP text similarity with predefined "
                    "styling rules. They are not generated by a trained "
                    "outfit-compatibility model."
                )


# =========================================================
# 17. COLOUR STUDIO
# =========================================================

elif active_section == "Colour Studio":

    st.markdown("## Find your colour story")
    st.markdown(
        '<div class="drape-section-note">Explore the colours in a clothing '
        'image and discover combinations that work alongside them.</div>',
        unsafe_allow_html=True,
    )

    color_upload = st.file_uploader(
        "Choose an outfit or clothing image",
        type=["jpg", "jpeg", "png"],
        key="color_upload",
        label_visibility="collapsed",
    )

    if color_upload:
        color_image = Image.open(color_upload).convert("RGB")
        preview_col, action_col = st.columns([1, 2], gap="large")

        with preview_col:
            st.image(color_image, caption="Your selected image", use_container_width=True)

        with action_col:
            st.markdown("#### Explore its palette")
            st.markdown(
                '<div class="drape-section-note">Extract the dominant colours '
                'and view optional harmony suggestions.</div>',
                unsafe_allow_html=True,
            )

            if st.button("Explore colours", use_container_width=True):
                with st.spinner("Reading the colour palette..."):
                    display_color_palette(color_image)


# =========================================================
# 18. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div class="drape-footer">
        <span style="font-family:Georgia,serif;letter-spacing:.2em;font-weight:600;">
            DRAPE
        </span><br>
        AI-powered fashion discovery & styling assistant<br>
        Thoughtful discovery. Personal expression.
    </div>
    """,
    unsafe_allow_html=True,
)
