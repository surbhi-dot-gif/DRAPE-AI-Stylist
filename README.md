# DRAPE - AI Stylist
Run: `pip install -r requirements.txt` then `streamlit run app.py` (first run downloads CLIP).

- **My Wardrobe** (`modules/wardrobe.py`): upload, auto-suggested category and colour, edit, filter, remove. Stored in `data/`.
- **Style an Event** (`modules/styling.py`): CLIP similarity plus occasion tags, preferred colour and colour rules.
- **Complete the Look** (`modules/products.py`): add real products to `products.json` as
  `{"name","category","events","description","price","retailer","url","image"}`; otherwise labelled search links are shown.

## Limitations
- Wardrobe is local files: on Streamlit Community Cloud it can be lost on restart or redeploy, and all visitors share it.
- No affiliate tracking is configured.
