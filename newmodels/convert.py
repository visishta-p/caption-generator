import pickle
import json

# Load the Tokenizer from the pickle file
with open("tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)

# Convert to JSON format
tokenizer_json = tokenizer.to_json()

# Save tokenizer as JSON (portable format)
with open("tokenizer_config.json", "w") as json_file:
    json.dump(tokenizer_json, json_file)

