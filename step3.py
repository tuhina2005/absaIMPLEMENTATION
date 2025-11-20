import json
import spacy

# ----------------------------
# CONFIG
# ----------------------------
SPACY_MODEL = "en_core_web_md"
SIMILARITY_THRESHOLD = 0.50  # Lowered slightly to catch more dishes

# 1. HARD RULES: Force specific ambiguous words to categories
DIRECT_MAP = {
    "ambience": "ambience", "atmosphere": "ambience", "decor": "ambience", 
    "place": "ambience", "vibe": "ambience", "setting": "ambience", "environment": "ambience",
    "service": "service", "staff": "service", "waiter": "service", "server": "service",
    "price": "price", "cost": "price", "value": "price", "bill": "price", "expensive": "price", "cheap": "price"
}

# 2. ANCHORS: Updated 'food' to include drinks and desserts
CATEGORY_ANCHORS = {
    # ADDED: "drink beverage dessert sweet cake coffee"
    "food": "food dish taste flavor meal cuisine delicious drink beverage dessert sweet cake coffee eat hungry",
    "service": "service waiter staff server manager attentive rude fast slow helpful professional",
    "ambience": "ambience atmosphere decor music lighting cozy noisy clean hygiene view comfortable",
    "price": "price cost expensive cheap value affordable bill check money worth",
}

# 3. GENERIC STOPLIST: Prevent these from appearing in the detailed "food_items" list
GENERIC_STOPLIST = {
    "food", "meal", "lunch", "dinner", "breakfast", "brunch", 
    "dish", "cuisine", "appetizer", "entree", "main", "dessert", "beverage", "drink",
    "italian", "chinese", "mexican", "american", "asian", "french", "indian",
    "place", "restaurant", "spot", "location", "area", 
    "menu", "options", "selection", "thing", "stuff", "everything"
}

# ----------------------------
# LOAD spaCy
# ----------------------------
nlp = spacy.load(SPACY_MODEL)
CATEGORY_DOCS = {cat: nlp(text) for cat, text in CATEGORY_ANCHORS.items()}

# ----------------------------
# UTIL: Map aspect to category
# ----------------------------
def map_aspect_to_category(aspect_term):
    cleaned = aspect_term.lower().strip()
    
    # 1. Check Direct Map first
    if cleaned in DIRECT_MAP:
        return DIRECT_MAP[cleaned]

    # 2. Use spaCy vectors
    doc = nlp(cleaned)
    if not doc.vector_norm:
        return None

    best_cat = None
    best_sim = 0.0

    for cat, anchor_doc in CATEGORY_DOCS.items():
        sim = doc.similarity(anchor_doc)
        if sim > best_sim:
            best_sim = sim
            best_cat = cat

    if best_sim >= SIMILARITY_THRESHOLD:
        return best_cat
    
    return None

# ----------------------------
# MAIN LOGIC
# ----------------------------
def build_restaurant_profiles(review_json_path, output_json="restaurant_profiles.json"):
    with open(review_json_path, "r", encoding="utf-8") as f:
        reviews = json.load(f)

    restaurant_profiles = {}

    for review in reviews.values():
        rest_name = review.get("restaurant_name")
        rest_id = review.get("business_id")
        
        if rest_name not in restaurant_profiles:
            restaurant_profiles[rest_name] = {
                "restaurant_name": rest_name,
                "business_id": rest_id,
                "review_count": 0,
                "categories": {
                    "food": {"avg_sentiment": 0.0, "top_items": {}},
                    "service": {"avg_sentiment": 0.0, "top_items": {}},
                    "ambience": {"avg_sentiment": 0.0, "top_items": {}},
                    "price": {"avg_sentiment": 0.0, "top_items": {}},
                },
                "food_items": {},
                "cuisines": {} 
            }

        profile = restaurant_profiles[rest_name]
        profile["review_count"] += 1

        for aspect_tuple in review.get("aspects", []):
            aspect, sentiment = aspect_tuple
            aspect = aspect.strip().lower()

            # Numeric sentiment
            if sentiment.lower() in ["positive", "pos"]:
                val = 1
            elif sentiment.lower() in ["negative", "neg"]:
                val = -1
            else:
                val = 0

            # Get Category
            cat = map_aspect_to_category(aspect)

            # ------------------------------------------------------
            # LOGIC: Non-Food Categories (Service, Ambience, Price)
            # ------------------------------------------------------
            if cat in ["service", "ambience", "price"]:
                # Add to Category Stats
                if "vals" not in profile["categories"][cat]:
                    profile["categories"][cat]["vals"] = []
                profile["categories"][cat]["vals"].append(val)

                # Add to Category Top Items
                if aspect not in profile["categories"][cat]["top_items"]:
                    profile["categories"][cat]["top_items"][aspect] = []
                profile["categories"][cat]["top_items"][aspect].append(val)
                
                # Stop processing (don't add to food_items)
                continue 

            # ------------------------------------------------------
            # LOGIC: Food & Unknown Items
            # ------------------------------------------------------
            
            # 1. If it is "Food" (High similarity to food anchors):
            #    Add it to the Generic Food Category Stats
            if cat == "food":
                if "vals" not in profile["categories"]["food"]:
                    profile["categories"]["food"]["vals"] = []
                profile["categories"]["food"]["vals"].append(val)

                if aspect not in profile["categories"]["food"]["top_items"]:
                    profile["categories"]["food"]["top_items"][aspect] = []
                profile["categories"]["food"]["top_items"][aspect].append(val)

            # 2. If it is "Food" OR "Unknown" (None):
            #    Add it to the Detailed Food Items List (if not generic)
            is_potential_food = (cat == "food") or (cat is None)
            
            if is_potential_food and aspect not in GENERIC_STOPLIST:
                if aspect not in profile["food_items"]:
                    profile["food_items"][aspect] = {"vals": [], "mentions": 0}
                profile["food_items"][aspect]["vals"].append(val)
                profile["food_items"][aspect]["mentions"] += 1

    # ------------------------
    # Compute averages
    # ------------------------
    for rest, prof in restaurant_profiles.items():
        # Category Averages
        for cat, cat_data in prof["categories"].items():
            vals = cat_data.pop("vals", [])
            cat_data["avg_sentiment"] = sum(vals)/len(vals) if vals else 0.0
            
            for item, vlist in cat_data["top_items"].items():
                cat_data["top_items"][item] = sum(vlist)/len(vlist) if vlist else 0.0

        # Food Items Averages
        for item, data in prof["food_items"].items():
            vals = data.pop("vals", [])
            data["avg_sentiment"] = sum(vals)/len(vals) if vals else 0.0

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(restaurant_profiles, f, indent=2, ensure_ascii=False)

    return restaurant_profiles

if __name__ == "__main__":
    profiles = build_restaurant_profiles("review_level_aspects.json")
    print(json.dumps(profiles, indent=2))