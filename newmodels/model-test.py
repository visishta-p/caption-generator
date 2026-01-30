import tensorflow as tf

# Load the model
model = tf.keras.models.load_model("mymodel.keras")

# Print model input shapes
print("Model Inputs:")
for i, input_tensor in enumerate(model.inputs):
    print(f" Input {i}: shape = {input_tensor.shape}")
