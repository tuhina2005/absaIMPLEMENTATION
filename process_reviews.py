"""
Full merged pipeline:
- Clean & preprocess reviews
- Sentence-split
- Run PyABSA aspect extraction + sentiment
- Semantic mapping of aspects -> categories using spaCy vectors
- Keep per-food-item sentiment
- Infer cuisine(s) per restaurant from food items (vector similarity)
- Output restaurant profiles (JSON / CSV)
"""

import pandas as pd
import re
import emoji
import nltk
from nltk.tokenize import sent_tokenize
from collections import defaultdict, Counter
import json
import math
import time

# External models
import spacy

# PyABSA: safe import/loader - different versions behave slightly differently
try:
    from pyabsa import ATEPCCheckpointManager
    ATEPC_AVAILABLE = True
except Exception as e:
    print("Warning: pyabsa import failed. Install pyabsa and retry.")
    ATEPC_AVAILABLE = False

# ---------------------------
# CONFIG
# ---------------------------
SPACY_MODEL = "en_core_web_md"  # or en_core_web_lg
PYABSA_CHECKPOINT = "english"   # change to 'multilingual' if preferred
SIMILARITY_THRESHOLD = 0.45     # threshold to map an aspect -> category
CUISINE_SIM_THRESHOLD = 0.45    # threshold to map food item -> cuisine

# Minimal cuisine anchors (representative phrases); you can extend this list later.
CUISINE_ANCHORS = {
    "italian": ["pizza", "pasta", "risotto", "gnocchi", "margherita", "carbonara"],
    "indian": ["biryani", "dal", "curry", "tandoori", "chaat", "masala"],
    "chinese": ["noodles", "fried rice", "manchurian", "dimsum", "szechuan"],
    "mexican": ["taco", "burrito", "quesadilla", "salsa", "enchilada"],
    "american": ["burger", "fries", "steak", "bbq", "ribs"],
    "japanese": ["sushi", "ramen", "tempura", "udon"],
    # add more cuisines as you wish
}

# ---------------------------
# SETUP / LOAD MODELS
# ---------------------------
nltk.download('punkt')

print("Loading spaCy model:", SPACY_MODEL)
nlp = spacy.load(SPACY_MODEL)

# precompute cuisine anchor docs
CUISINE_DOCS = {c: nlp(" ".join(v)) for c, v in CUISINE_ANCHORS.items()}

if ATEPC_AVAILABLE:
    print("Loading PyABSA aspect extractor (may auto-download checkpoint)...")
    try:
        atepc_extractor = ATEPCCheckpointManager.get_aspect_extractor(
            checkpoint=PYABSA_CHECKPOINT,
            auto_device=True
        )
    except Exception as e:
        print("Failed to load PyABSA via ATEPCCheckpointManager:", e)
        atepc_extractor = None
else:
    atepc_extractor = None


# ---------------------------
# UTIL: cleaning + sentence-split
# ---------------------------
NEGATION_KEEP = {"not", "n't", "never", "no"}  # we don't remove these words

def clean_text(text: str) -> str:
    """Lowercase, remove emojis, keep useful negations, remove most special chars."""
    if not isinstance(text, str):
        return ""
    # lowercase
    t = text.lower()

    # remove emojis
    t = emoji.replace_emoji(t, "")

    # replace multiple dots/ellipses with a single dot
    t = re.sub(r"\.{2,}", ".", t)

    # keep letters, numbers, basic punctuation .,!?' and keep negation tokens
    # We'll remove other punctuation but preserve spaces
    # First, temporarily mark negation contractions so they aren't stripped (e.g., "wasn't" => "was_NOT")
    t = re.sub(r"\b(n't)\b", " n't ", t)  # keep n't token separated
    t = re.sub(r"\b(aren't|isn't|wasn't|weren't|haven't|hasn't|don't|didn't|can't|couldn't|wouldn't|shouldn't)\b",
               lambda m: m.group(0).replace("'", " ' "), t)

    # remove unwanted characters
    t = re.sub(r"[^a-z0-9\s\.\,\!\?\'\-]", " ", t)

    # collapse spaces
    t = re.sub(r"\s+", " ", t).strip()

    return t

def split_sentences(text: str):
    """Split into sentences using nltk (preserves short sentences)."""
    if not text:
        return []
    sents = sent_tokenize(text)
    # strip and keep sentences with >2 characters
    sents = [s.strip() for s in sents if len(s.strip()) > 2]
    return sents

# ---------------------------
# UTIL: spaCy semantic categorization
# ---------------------------
ASPECT_ANCHORS = {
    "food": nlp("food dish taste flavor meal cuisine"),
    "service": nlp("service waiter staff server manager attentive rude chef"),
    "ambience": nlp("ambience atmosphere decor music lighting cozy noisy"),
    "price": nlp("price cost expensive cheap value affordable"),
    "cleanliness": nlp("clean cleanliness hygiene washroom dirty sanitary"),
}

def categorize_aspect_spacy(aspect_term: str, threshold: float = SIMILARITY_THRESHOLD):
    """Return category name if aspect_term is semantically similar enough to an anchor."""
    if not aspect_term or not isinstance(aspect_term, str):
        return None
    doc = nlp(aspect_term)
    if not doc.vector_norm:
        return None
    best_cat = None
    best_score = 0.0
    for cat, anchor_doc in ASPECT_ANCHORS.items():
        try:
            sim = doc.similarity(anchor_doc)
        except Exception:
            sim = 0.0
        if sim > best_score:
            best_score = sim
            best_cat = cat
    if best_score >= threshold:
        return best_cat
    return None

def infer_cuisines_from_food_items(food_items: list, threshold: float = CUISINE_SIM_THRESHOLD):
    """
    Given list of food item strings, compute similarity to cuisine anchors and return scores.
    Returns dict cuisine -> score (0..1) aggregated (mean) across items that match.
    """
    if not food_items:
        return {}
    cuisine_scores_acc = defaultdict(list)
    for item in food_items:
        doc = nlp(item)
        if not doc.vector_norm:
            continue
        for cuisine, anchor_doc in CUISINE_DOCS.items():
            try:
                sim = doc.similarity(anchor_doc)
            except Exception:
                sim = 0.0
            if sim >= threshold:
                cuisine_scores_acc[cuisine].append(sim)
    # mean score per cuisine
    cuisine_scores = {c: sum(v)/len(v) for c, v in cuisine_scores_acc.items() if len(v) > 0}
    return cuisine_scores

# ---------------------------
# UTIL: safe PyABSA extraction wrapper
# ---------------------------
def run_pyabsa_extract(text: str):
    """Call PyABSA extractor safely and normalize return to list of dicts."""
    if atepc_extractor is None:
        return []
    try:
        # Some PyABSA versions use .extract(), some use .predict() or .extract_aspect
        # We try .extract first (as in examples), and fallback to .predict.
        try:
            out = atepc_extractor.extract(text, pred_sentiment=True)
        except Exception:
            out = atepc_extractor.predict(text, pred_sentiment=True)
    except Exception:
        # if anything fails, return empty
        return []
    # normalise: if out is a dict -> wrap in list, if list -> return as is
    if isinstance(out, dict):
        return [out]
    elif isinstance(out, list):
        return out
    else:
        return []

# ---------------------------
# CORE: per-review -> aspects + sentiments
# ---------------------------
def parse_aspects_from_sentence(sentence: str):
    """
    Returns list of tuples (aspect_term, sentiment_label) for the sentence
    using PyABSA. If PyABSA isn't available, returns an empty list.
    """
    results = run_pyabsa_extract(sentence)
    aspects = []
    for sent_res in results:
        # depending on version keys might be: 'aspect', 'sentiment', or 'aspect_term'
        if isinstance(sent_res, dict):
            # find possible keys
            asp_key = None
            sent_key = None
            for k in sent_res.keys():
                if k.lower().startswith("aspect"):
                    asp_key = k
                if k.lower().startswith("sentiment"):
                    sent_key = k
            if asp_key and sent_key:
                asp_list = sent_res.get(asp_key, [])
                sent_list = sent_res.get(sent_key, [])
                for a, s in zip(asp_list, sent_list):
                    aspects.append((a, s))
    return aspects

# ---------------------------
# MAIN: compute restaurant profiles
# ---------------------------
def compute_restaurant_profiles(df: pd.DataFrame, show_progress=True):
    """
    Input: dataframe with at least columns ['text', 'restaurant_name']
    Output: dict restaurant_name -> profile dict
    """
    profiles = {}
    restaurants = df['restaurant_name'].unique().tolist()
    total_rest = len(restaurants)
    start_time = time.time()
    for i, rest in enumerate(restaurants, start=1):
        sub = df[df['restaurant_name'] == rest]
        # accumulators
        category_scores = defaultdict(list)   # e.g., 'food' -> [1, -1, ...]
        food_item_scores = defaultdict(list)  # 'pizza' -> [1, -1, ...]
        food_item_mentions = Counter()

        # Option: iterate sentences directly to avoid PyABSA splitting surprises
        for _, row in sub.iterrows():
            sentences = row.get('sentences') or []
            for s in sentences:
                aspects = parse_aspects_from_sentence(s)
                if not aspects:
                    continue
                for asp_term, sentiment_label in aspects:
                    # normalize asp_term (string)
                    if not isinstance(asp_term, str):
                        continue
                    asp_term = asp_term.strip().lower()
                    # numeric sentiment
                    if sentiment_label is None:
                        sentiment_label = ""
                    label = sentiment_label.lower()
                    if "pos" in label:
                        val = 1
                    elif "neg" in label:
                        val = -1
                    else:
                        val = 0

                    # map to category via spaCy semantic similarity
                    cat = categorize_aspect_spacy(asp_term)
                    if cat:
                        category_scores[cat].append(val)
                    else:
                        # treat as food item (keeps item-level granularity)
                        food_item_scores[asp_term].append(val)
                        food_item_mentions[asp_term] += 1

        # compute averages for categories
        final_profile = {}
        for cat in ASPECT_ANCHORS.keys():
            vals = category_scores.get(cat, [])
            final_profile[cat] = sum(vals) / len(vals) if len(vals) > 0 else 0.0

        # food items aggregated score & count
        final_profile['food_items'] = {item: (sum(vals)/len(vals)) if len(vals)>0 else 0.0
                                      for item, vals in food_item_scores.items()}
        final_profile['food_item_counts'] = dict(food_item_mentions)

        # cuisine inference from food items
        final_profile['cuisines'] = infer_cuisines_from_food_items(list(final_profile['food_items'].keys()))

        # add meta counts
        final_profile['review_count'] = len(sub)
        # also add total food mentions
        final_profile['total_food_mentions'] = sum(food_item_mentions.values())

        profiles[rest] = final_profile

        if show_progress and (i % 10 == 0 or i == total_rest):
            elapsed = time.time() - start_time
            print(f"[{i}/{total_rest}] processed '{rest}' (reviews={len(sub)}). elapsed={elapsed:.1f}s")

    return profiles

# ---------------------------
# IO: wrapper pipeline
# ---------------------------
def run_pipeline(csv_path, output_json="restaurant_profiles.json", output_csv="restaurant_profiles.csv"):
    print("Loading CSV:", csv_path)
    df = pd.read_csv(csv_path, dtype=str)  # read as string to avoid weird dtype issues
    # keep required columns
    if 'text' not in df.columns or 'restaurant_name' not in df.columns:
        raise ValueError("CSV must contain 'text' and 'restaurant_name' columns")

    # drop exact duplicate texts
    df = df.drop_duplicates(subset=['text']).reset_index(drop=True)

    print("Cleaning text and splitting into sentences...")
    df['clean_text'] = df['text'].apply(clean_text)
    df['sentences'] = df['clean_text'].apply(split_sentences)

    # run aspect extraction + spaCy mapping
    print("Computing restaurant profiles (this will call PyABSA sentence-by-sentence)...")
    profiles = compute_restaurant_profiles(df)

    # Save JSON
    with open(output_json, 'w', encoding='utf8') as f:
        json.dump(profiles, f, indent=2, ensure_ascii=False)

    # Also flatten to CSV for quick glance
    rows = []
    for rest, prof in profiles.items():
        row = {
            'restaurant_name': rest,
            'review_count': prof.get('review_count', 0),
            'food': prof.get('food', 0.0),
            'service': prof.get('service', 0.0),
            'ambience': prof.get('ambience', 0.0),
            'price': prof.get('price', 0.0),
            'cleanliness': prof.get('cleanliness', 0.0),
            'staff': prof.get('staff', 0.0),
            'food_items': "; ".join([f"{k}:{v:.2f}" for k, v in prof.get('food_items', {}).items()]),
            'food_item_counts': "; ".join([f"{k}:{v}" for k, v in prof.get('food_item_counts', {}).items()]),
            'cuisines': "; ".join([f"{k}:{v:.2f}" for k, v in prof.get('cuisines', {}).items()]),
            'total_food_mentions': prof.get('total_food_mentions', 0)
        }
        rows.append(row)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_csv, index=False)

    print("Saved:", output_json, "and", output_csv)
    return profiles

# ---------------------------
# Example usage:
profiles = run_pipeline("test.csv")
print(json.dumps(profiles, indent=2)[:1000])
# ---------------------------
