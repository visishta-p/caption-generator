import h5py
with h5py.File('mymodel.h5', 'r') as f:
    keras_version = f.attrs.get('keras_version')
print(f"Keras version used: {keras_version}")
