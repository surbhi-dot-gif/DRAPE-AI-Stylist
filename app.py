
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

    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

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
# 12. DISPLAY FASHION SEARCH RESULTS
# =========================================================

def display_results(results):

    if results.empty:

        st.info("No matching fashion items found.")

        return

    columns = st.columns(3)

    for index, (_, row) in enumerate(results.iterrows()):

        with columns[index % 3]:

            try:

                image = load_dataset_image(
                    row["image_path"]
                )

                st.image(
                    image,
                    use_container_width=True
                )

                st.caption(
                    f"Similarity: {row['similarity_score']:.3f}"
                )

            except Exception as error:

                st.warning(
                    f"Could not load image: {error}"
                )


# =========================================================
# 13. DISPLAY CATEGORY PREDICTIONS
# =========================================================

def display_predictions(predictions):

    for category, score in predictions:

        st.write(
            f"**{category}** — {score:.2f}%"
        )


# =========================================================
# 14. DISPLAY COLOUR PALETTE
# =========================================================

def display_color_palette(image):

    colors, percentages = extract_dominant_colors(image)

    st.subheader("Dominant Colours")

    columns = st.columns(len(colors))

    for column, rgb, percentage in zip(
        columns, colors, percentages
    ):

        hex_color = "#{:02x}{:02x}{:02x}".format(
            *rgb
        )

        with column:

            st.markdown(
                f"""
                <div style="
                    background-color:{hex_color};
                    height:75px;
                    border-radius:10px;
                    border:1px solid #cccccc;">
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption(hex_color)

            st.caption(f"{percentage:.1f}%")

    st.subheader("Colour Coordination")

    harmony = generate_color_harmony(colors[0])

    for name, suggestions in harmony.items():

        st.write(f"**{name}**")

        columns = st.columns(len(suggestions))

        for column, rgb in zip(columns, suggestions):

            hex_color = "#{:02x}{:02x}{:02x}".format(
                *rgb
            )

            with column:

                st.markdown(
                    f"""
                    <div style="
                        background-color:{hex_color};
                        height:55px;
                        border-radius:8px;
                        border:1px solid #cccccc;">
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.caption(hex_color)

    st.caption(
        "Colour suggestions are generated using HSV colour harmony "
        "rules and are intended as optional styling inspiration."
    )


# =========================================================
# 15. APPLICATION DESIGN
# =========================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 48px;
        font-weight: 800;
        letter-spacing: 3px;
        text-align: center;
    }

    .subtitle {
        text-align: center;
        font-size: 17px;
        margin-bottom: 30px;
        color: #888888;
    }

    .section-heading {
        font-size: 25px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-title">DRAPE</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Fashion Discovery & Styling Assistant'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =========================================================
# 16. APPLICATION TABS
# =========================================================

tab1, tab2, tab3 = st.tabs(
    [
        "🔍 Fashion Discovery",
        "👗 Complete the Look",
        "🎨 Colour Studio"
    ]
)


# =========================================================
# TAB 1 — FASHION DISCOVERY
# =========================================================

with tab1:

    st.header("Discover Your Style")

    search_mode = st.radio(
        "Choose your discovery method",
        [
            "Text Search",
            "Image Search"
        ],
        horizontal=True
    )

    if search_mode == "Text Search":

        query = st.text_input(
            "Describe the fashion item you are looking for",
            placeholder="Example: white oversized casual cotton shirt"
        )

        if st.button(
            "Discover Fashion",
            use_container_width=True
        ):

            if not query.strip():

                st.warning(
                    "Please enter a search description."
                )

            else:

                with st.spinner(
                    "Searching the fashion collection..."
                ):

                    results = search_by_text(
                        query,
                        top_k=6
                    )

                st.subheader("Matching Fashion Items")

                display_results(results)

    else:

        uploaded_image = st.file_uploader(
            "Upload a fashion image",
            type=["jpg", "jpeg", "png"],
            key="discovery_upload"
        )

        if uploaded_image:

            image = Image.open(
                uploaded_image
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded Fashion Image",
                width=300
            )

            if st.button(
                "Analyse Image & Find Similar Items",
                use_container_width=True
            ):

                with st.spinner(
                    "Analysing your fashion image..."
                ):

                    predictions = predict_fashion_category(
                        image
                    )

                    results = search_by_image(
                        image,
                        top_k=6
                    )

                st.subheader("Predicted Categories")

                display_predictions(predictions)

                st.subheader("Similar Fashion Items")

                display_results(results)


# =========================================================
# TAB 2 — COMPLETE THE LOOK
# =========================================================

with tab2:

    st.header("Complete the Look")

    st.write(
        "Upload a clothing item to explore complementary "
        "fashion pieces and create an outfit."
    )

    outfit_upload = st.file_uploader(
        "Upload your clothing item",
        type=["jpg", "jpeg", "png"],
        key="outfit_upload"
    )

    if outfit_upload:

        outfit_image = Image.open(
            outfit_upload
        ).convert("RGB")

        st.image(
            outfit_image,
            caption="Your Selected Item",
            width=300
        )

        if st.button(
            "Generate Outfit Suggestions",
            use_container_width=True
        ):

            with st.spinner(
                "Understanding your fashion item..."
            ):

                predictions = predict_fashion_category(
                    outfit_image
                )

                main_category = predictions[0][0]

            st.subheader("Item Understanding")

            st.write(
                f"Detected category: **{main_category}**"
            )

            if main_category not in OUTFIT_RULES:

                st.info(
                    "Outfit recommendations are not yet "
                    "available for this category."
                )

            else:

                recommendations = OUTFIT_RULES[
                    main_category
                ]

                st.subheader("Your Outfit Suggestions")

                for item_type, prompt in recommendations.items():

                    st.markdown(
                        f"### {item_type}"
                    )

                    st.caption(
                        f"Styling concept: {prompt}"
                    )

                    with st.spinner(
                        f"Finding {item_type.lower()}..."
                    ):

                        results = search_by_text(
                            prompt,
                            top_k=3
                        )

                    display_results(results)

            st.caption(
                "Recommendations combine CLIP text similarity "
                "with predefined styling rules. They are not "
                "predictions from a trained outfit-compatibility model."
            )


# =========================================================
# TAB 3 — COLOUR STUDIO
# =========================================================

with tab3:

    st.header("Colour Studio")

    st.write(
        "Explore the dominant colours in your clothing "
        "and discover possible colour combinations."
    )

    color_upload = st.file_uploader(
        "Upload an outfit or clothing image",
        type=["jpg", "jpeg", "png"],
        key="color_upload"
    )

    if color_upload:

        color_image = Image.open(
            color_upload
        ).convert("RGB")

        st.image(
            color_image,
            caption="Selected Image",
            width=300
        )

        if st.button(
            "Analyse Colours",
            use_container_width=True
        ):

            with st.spinner(
                "Extracting dominant colours..."
            ):

                display_color_palette(
                    color_image
                )


# =========================================================
# 17. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#888888;">
        <b>DRAPE</b><br>
        AI-Powered Fashion Discovery & Styling Assistant<br>
        Powered by pretrained CLIP and visual colour analysis.
    </div>
    """,
    unsafe_allow_html=True
)