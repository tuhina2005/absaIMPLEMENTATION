from pyabsa import AspectTermExtraction as ATEPC

# 1. Initialize the model
# 'multilingual' is great for general use, but since you are doing restaurants,
# we can let it auto-download the best available checkpoint.
# auto_device=True will use your GPU if available, otherwise CPU.
aspect_extractor = ATEPC.AspectExtractor('multilingual', auto_device=True)

# 2. Define a test sentence (from your project document)
text = '''quiet romantic place with great ambience'''
# 3. Run inference
# pred_sentiment=True tells it to predict positive/negative, not just find the words.
result = aspect_extractor.predict(
    text,
    pred_sentiment=True
)

# 4. Print the raw result to see what we got
import json
print(json.dumps(result, indent=2))