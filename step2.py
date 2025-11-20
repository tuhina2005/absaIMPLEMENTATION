import pandas as pd
from pyabsa import ATEPCCheckpointManager
from collections import defaultdict

# ---------------------------
# CONFIG
# ---------------------------
PYABSA_CHECKPOINT = "english"  # or 'multilingual'
AUTO_DEVICE = True             # GPU if available

# ---------------------------
# LOAD PYABSA MODEL
# ---------------------------
print("Loading PyABSA model...")
atepc_extractor = ATEPCCheckpointManager.get_aspect_extractor(
    checkpoint=PYABSA_CHECKPOINT,
    auto_device=AUTO_DEVICE
)
print("Model loaded!")

# ---------------------------
# UTILITY: run PyABSA safely per sentence
# ---------------------------
def extract_aspects_from_sentence(sentence):
    """
    Returns list of tuples: (aspect_term, sentiment_label)
    """
    try:
        res = atepc_extractor.predict(sentence, print_result=False, pred_sentiment=True)
    except Exception:
        return []

    aspects = []
    # PyABSA can return list of dicts per sentence
    if isinstance(res, list):
        for r in res:
            if "aspect" in r and "sentiment" in r:
                for a, s in zip(r["aspect"], r["sentiment"]):
                    aspects.append((a, s))
    elif isinstance(res, dict):
        if "aspect" in res and "sentiment" in res:
            for a, s in zip(res["aspect"], res["sentiment"]):
                aspects.append((a, s))
    return aspects

# ---------------------------
# MAIN: process review-level
# ---------------------------
def process_reviews(csv_path):
    df = pd.read_csv(csv_path, dtype=str)
    review_results = {}

    for idx, row in df.iterrows():
        review_id = row.get("review_id", str(idx))
        business_id = row.get("business_id", "")
        restaurant_name = row.get("restaurant_name", "")
        stars = float(row.get("stars", 0))
        sentences = row.get("sentences", "[]")
        # convert string to list if saved as string
        if isinstance(sentences, str):
            import ast
            try:
                sentences = ast.literal_eval(sentences)
            except:
                sentences = [sentences]

        review_aspects = []
        for sent in sentences:
            sent = str(sent).strip()
            if len(sent) == 0:
                continue
            aspects = extract_aspects_from_sentence(sent)
            review_aspects.extend(aspects)

        review_results[review_id] = {
            "restaurant_name": restaurant_name,
            "business_id": business_id,
            "stars": stars,
            "aspects": review_aspects
        }

    return review_results

# ---------------------------
# USAGE
# ---------------------------
if __name__ == "__main__":
    input_csv = "cleaned_reviews.csv"  # your cleaned CSV path
    output_json = "review_level_aspects.json"

    results = process_reviews(input_csv)

    # Save to JSON
    import json
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Saved review-level PyABSA output to {output_json}")
