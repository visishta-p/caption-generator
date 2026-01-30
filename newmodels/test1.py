import pickle

# Load the original tokenizer
with open('tokenizer.pkl', 'rb') as file:
    tokenizer = pickle.load(file)

# Save the tokenizer configuration and word index
tokenizer_config = tokenizer.to_json()
word_index = tokenizer.word_index

# Save these to files
with open('tokenizer_config.json', 'w') as config_file:
    config_file.write(tokenizer_config)

with open('word_index.pkl', 'wb') as index_file:
    pickle.dump(word_index, index_file)
