from tensorflow.keras.models import load_model
model = load_model('mymodel.h5')
model.save('mymodel1.keras', save_format='keras')

