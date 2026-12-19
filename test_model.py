from tensorflow.keras.models import load_model
from predict_fish import predict_single_image

model = load_model("best_transfer.h5")

class_names = [
    "Black Sea Sprat",
    "Gilt-Head Bream",
    "Horse Mackerel",
    "Red Mullet",
    "Red Sea Bream",
    "Sea Bass",
    "Shrimp",
    "Striped Red Mullet",
    "Trout"
]

img_path = input("Enter image name (e.g., 00002.png): ")

predict_single_image(model, img_path, class_names)