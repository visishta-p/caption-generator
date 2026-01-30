from flask import Flask, request, jsonify
import cv2
import numpy as np
import os
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense, LSTM, Embedding, RepeatVector, Concatenate, TimeDistributed, Activation, Input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from flask_cors import CORS

# Load tokenizer
with open('../newmodels/tokenizer_config.json') as f:
    tokenizer = tokenizer_from_json(f.read())

vocab = tokenizer.word_index
inv_vocab = {v: k for k, v in vocab.items()}

embedding_size = 128
max_len = 34
vocab_size = len(vocab)

# Load MobileNetV2 model for feature extraction
mobilenet = MobileNetV2(include_top=False, weights='imagenet', input_shape=(224, 224, 3), pooling='avg')
print("="*50)
print("MobileNetV2 model loaded")

# Define the image model
image_input = Input(shape=(1280,))
image_model = Dense(embedding_size, activation='relu')(image_input)
image_model = RepeatVector(max_len)(image_model)

# Define the language model
language_input = Input(shape=(max_len,))
language_model = Embedding(input_dim=vocab_size, output_dim=embedding_size)(language_input)
language_model = LSTM(256, return_sequences=True)(language_model)
language_model = TimeDistributed(Dense(embedding_size))(language_model)

# Combine the models
conca = Concatenate()([image_model, language_model])
x = LSTM(128, return_sequences=True)(conca)
x = LSTM(512, return_sequences=False)(x)
x = Dense(vocab_size)(x)
out = Activation('softmax')(x)

# Final captioning model
model = Model(inputs=[image_input, language_input], outputs=out)
model.compile(loss='categorical_crossentropy', optimizer='RMSprop', metrics=['accuracy'])

# Load the trained model (in .keras format)
model = load_model('../newmodels/mymodel.keras')
print("="*50)
print("Captioning model loaded")

# Initialize Flask app
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

@app.route('/generateCaption', methods=['POST'])
def generate_caption():
    file = request.files.get('file')
    if not file:
        return jsonify({"error": "No file provided"}), 400

    filepath = 'static/temp.jpg'
    os.makedirs('static', exist_ok=True)
    file.save(filepath)

    img = cv2.imread(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)

    features = mobilenet.predict(img).reshape(1, 1280)
    print("="*50)
    print("Features extracted")

    text_in = ['startseq']
    final_caption = ''
    print("="*50)
    print("Generating caption")

    for _ in range(max_len):
        sequence = [vocab[word] for word in text_in if word in vocab]
        padded = pad_sequences([sequence], maxlen=max_len, padding='post').reshape(1, max_len)
        preds = model.predict([features, padded])
        sampled_index = np.argmax(preds)
        sampled_word = inv_vocab.get(sampled_index, '')

        if sampled_word == 'endseq':
            break

        final_caption += ' ' + sampled_word
        text_in.append(sampled_word)

    return jsonify({'caption': final_caption.strip()})

if __name__ == '__main__':
    app.run(port=8004, debug=True)

