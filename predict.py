import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import sys

# Load the trained model
model = tf.keras.models.load_model("soil_classifier_model.h5")

# Class names — must match the folder names in Soil-Dataset, in alphabetical order
# (this is the order Keras assigns them automatically)
class_names = ['Alluvial soil','Black soil','Cinder soil','Clay soil','Laterite soil','Peat soil','Red soil','Yellow soil']

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # add batch dimension

    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    confidence = predictions[0][predicted_index] * 100

    print(f"Predicted soil type: {class_names[predicted_index]}")
    print(f"Confidence: {confidence:.2f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
    else:
        predict_image(sys.argv[1])