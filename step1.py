import pandas as pd
import re
import emoji
import nltk
from nltk.tokenize import sent_tokenize

nltk.download('punkt')

# ==================================================
# CLEANING FUNCTION
# ==================================================

def clean_review_text(text):
    if pd.isna(text):
        return ""

    text = text.lower()

    # Remove emojis
    text = emoji.replace_emoji(text, "")

    # Normalize "..." or "...." to single "."
    text = re.sub(r"\.{2,}", ".", text)

    # Remove extra newlines / blank lines
    text = re.sub(r"\n+", " ", text)

    # Remove special characters except .,!?'
    text = re.sub(r"[^a-zA-Z0-9\s\.\,\!\?']", " ", text)

    # Remove spaces before punctuation
    text = re.sub(r"\s+([.,!?])", r"\1", text)

    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==================================================
# PREPROCESS PIPELINE
# ==================================================

def preprocess_reviews(csv_path, output_csv="cleaned_reviews.csv"):
    df = pd.read_csv(csv_path)

    # -------- Remove duplicate review texts -------- #
    df = df.drop_duplicates(subset=["text"])

    # -------- Clean review text -------- #
    df["clean_text"] = df["text"].apply(clean_review_text)

    # -------- Sentence tokenization -------- #
    df["sentences"] = df["clean_text"].apply(lambda x: sent_tokenize(x))

    # -------- Keep ONLY required columns -------- #
    df_cleaned = df[[
        "restaurant_name",
        "business_id",
        "stars",
        "clean_text",
        "sentences"
    ]]

    # -------- Save final cleaned file -------- #
    df_cleaned.to_csv(output_csv, index=False)

    return df_cleaned


# ==================================================
# USAGE
# ==================================================

cleaned_df = preprocess_reviews("test.csv", "cleaned_reviews.csv")
print("Done! Saved cleaned file → cleaned_reviews.csv")
