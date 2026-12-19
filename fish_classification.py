"""
Fish Species Classification using Deep Learning (CNN + Transfer Learning)
Dataset: A Large Scale Fish Dataset (Kaggle) or any fish image dataset
Framework: TensorFlow / Keras
Author: [Your Name]
Semester: 4th Semester Deep Learning Project
"""
# ============================================================
# SECTION 1: IMPORTS
# ============================================================
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

# ============================================================
# SECTION 2: CONFIGURATION
# ============================================================
IMAGE_SIZE = (224, 224)       # Input size for MobileNetV2
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LR = 1e-5

# !! CHANGE THIS to your dataset path !!
# Dataset folder structure expected:
#   dataset/
#       Fish_Dataset/
#           Black Sea Sprat/
#               image1.png, image2.png ...
#           Gilt-Head Bream/
#               ...
#           ... (9 total species)
DATASET_PATH = "./dataset"

# ============================================================
# SECTION 3: DATA LOADING & AUGMENTATION
# ============================================================
def create_data_generators(dataset_path, image_size, batch_size):
    """
    Creates train, validation, and test data generators with augmentation.
    """
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2  # 80% train, 20% val
    )

    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42
    )

    val_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=42
    )

    # For final testing (same as validation here for demo; use separate test folder if available)
    test_generator = test_datagen.flow_from_directory(
        dataset_path,
        target_size=image_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, val_generator, test_generator


# ============================================================
# SECTION 4: MODEL BUILDING
# ============================================================
def build_transfer_learning_model(num_classes, input_shape=(224, 224, 3)):
    """
    Build a CNN model using MobileNetV2 as backbone (Transfer Learning).
    """
    # Load pre-trained MobileNetV2 (without top classification layer)
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )

    # Freeze base model layers initially
    base_model.trainable = False

    # Build the full model
    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs, outputs)

    return model, base_model


def build_custom_cnn(num_classes, input_shape=(224, 224, 3)):
    """
    Build a custom CNN from scratch (alternative approach).
    """
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 4
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Fully Connected
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    return model


# ============================================================
# SECTION 5: TRAINING
# ============================================================
def train_model(model, train_gen, val_gen, epochs, learning_rate, model_name="model"):
    """
    Compile and train the model with callbacks.
    """
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(f'best_{model_name}.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks
    )

    return history


def fine_tune_model(model, base_model, train_gen, val_gen, epochs, learning_rate):
    """
    Unfreeze top layers of base model for fine-tuning.
    """
    # Unfreeze top 30 layers of base model
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-9, verbose=1),
        ModelCheckpoint('best_finetuned_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    history_ft = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks
    )

    return history_ft


# ============================================================
# SECTION 6: EVALUATION & VISUALIZATION
# ============================================================
def plot_training_history(history, title="Training History", save_path="training_history.png"):
    """Plot accuracy and loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', color='blue')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', color='orange')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history['loss'], label='Train Loss', color='blue')
    axes[1].plot(history.history['val_loss'], label='Val Loss', color='orange')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")


def evaluate_model(model, test_gen, class_names):
    """Evaluate model and show confusion matrix & classification report."""
    test_gen.reset()
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_gen.classes[:len(y_pred)]

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: confusion_matrix.png")

    # Classification Report
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(report)

    # Overall accuracy
    accuracy = np.sum(y_pred == y_true) / len(y_true)
    print(f"Overall Test Accuracy: {accuracy * 100:.2f}%")

    return accuracy, cm, report


def visualize_predictions(model, test_gen, class_names, num_images=12):
    """Visualize sample predictions."""
    test_gen.reset()
    images, labels = next(test_gen)
    predictions = model.predict(images[:num_images])

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle('Sample Predictions', fontsize=14, fontweight='bold')

    for i, ax in enumerate(axes.flatten()):
        if i >= num_images:
            break
        ax.imshow(images[i])
        true_label = class_names[np.argmax(labels[i])]
        pred_label = class_names[np.argmax(predictions[i])]
        confidence = np.max(predictions[i]) * 100
        color = 'green' if true_label == pred_label else 'red'
        ax.set_title(f"True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)",
                     color=color, fontsize=8)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig("sample_predictions.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved: sample_predictions.png")


def plot_class_distribution(generator, class_names, save_path="class_distribution.png"):
    """Plot dataset class distribution."""
    class_counts = {}
    for cls in class_names:
        cls_path = os.path.join(generator.directory, cls)
        if os.path.exists(cls_path):
            class_counts[cls] = len(os.listdir(cls_path))

    plt.figure(figsize=(12, 6))
    bars = plt.bar(class_counts.keys(), class_counts.values(), color='steelblue', edgecolor='navy')
    plt.title('Fish Species Dataset Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Species', fontsize=12)
    plt.ylabel('Number of Images', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    for bar, val in zip(bars, class_counts.values()):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                 str(val), ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved: {save_path}")


# ============================================================
# SECTION 7: SINGLE IMAGE PREDICTION
# ============================================================
def predict_single_image(model, image_path, class_names, image_size=(224, 224)):
    """Predict the species of a single fish image."""
    from tensorflow.keras.preprocessing import image as keras_image

    img = keras_image.load_img(image_path, target_size=image_size)
    img_array = keras_image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    # Display
    plt.figure(figsize=(6, 5))
    plt.imshow(keras_image.load_img(image_path, target_size=image_size))
    plt.title(f"Predicted: {predicted_class}\nConfidence: {confidence:.2f}%",
              fontsize=12, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    print(f"\nPredicted Species : {predicted_class}")
    print(f"Confidence        : {confidence:.2f}%")
    print("\nTop-3 Predictions:")
    top3_idx = np.argsort(prediction[0])[-3:][::-1]
    for idx in top3_idx:
        print(f"  {class_names[idx]:30s}: {prediction[0][idx]*100:.2f}%")

    return predicted_class, confidence


# ============================================================
# SECTION 8: MAIN EXECUTION
# ============================================================
if __name__ == "__main__":

    print("\n" + "="*60)
    print("  FISH SPECIES CLASSIFICATION — DEEP LEARNING PROJECT")
    print("="*60 + "\n")

    # --- Step 1: Load Data ---
    print("[1/6] Loading dataset...")
    train_gen, val_gen, test_gen = create_data_generators(DATASET_PATH, IMAGE_SIZE, BATCH_SIZE)

    class_names = list(train_gen.class_indices.keys())
    num_classes = len(class_names)
    print(f"      Classes found: {num_classes}")
    print(f"      Classes: {class_names}")
    print(f"      Training samples: {train_gen.samples}")
    print(f"      Validation samples: {val_gen.samples}")

    # --- Step 2: Visualize Dataset ---
    print("\n[2/6] Visualizing dataset distribution...")
    plot_class_distribution(test_gen, class_names)

    # --- Step 3: Build Model ---
    print("\n[3/6] Building Transfer Learning model (MobileNetV2)...")
    model, base_model = build_transfer_learning_model(num_classes)

    # --- Step 4: Train (Feature Extraction Phase) ---
    print("\n[4/6] Training model (Feature Extraction Phase)...")
    history = train_model(model, train_gen, val_gen, EPOCHS, LEARNING_RATE, model_name="transfer")
    plot_training_history(history, "Phase 1: Transfer Learning", "history_phase1.png")

    # --- Step 5: Fine-Tune ---
    print("\n[5/6] Fine-tuning model (Unfreezing top layers)...")
    history_ft = fine_tune_model(model, base_model, train_gen, val_gen, FINE_TUNE_EPOCHS, FINE_TUNE_LR)
    plot_training_history(history_ft, "Phase 2: Fine-Tuning", "history_phase2.png")

    # --- Step 6: Evaluate ---
    print("\n[6/6] Evaluating on test set...")
    accuracy, cm, report = evaluate_model(model, test_gen, class_names)
    visualize_predictions(model, val_gen, class_names)

    # --- Save Final Model ---
    model.save("fish_classifier_final.h5")
    print("\nModel saved to fish_classifier_final.h5")

    print("\n" + "="*60)
    print(f"  FINAL TEST ACCURACY: {accuracy*100:.2f}%")
    print("="*60 + "\n")

    # --- Optional: Single Image Prediction ---
    predict_single_image(model, "00002.png", class_names)