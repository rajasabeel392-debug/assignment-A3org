import os
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# --- Assignment Key Points ---
# Layers: 1 Conv2D
# Epochs: 1
# Seed: 1
# Conv2D: (8,8,2) -> Filters=2, Kernel Size=(8,8)
# Batch size: 32
# Image size: 8x8
# Dense layer: 8x8x32 (This is likely the output size of the final dense layer, but the prompt is ambiguous.
# We will use the standard Keras structure and ensure the input to the first Dense layer is correct based on the 8x8 image size and 1 Conv2D layer.)

seed = 1
os.environ['PYTHONHASHSEED'] = str(seed)
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)
# tf.config.experimental.enable_op_determinism() # This function is deprecated or removed in newer TF versions, removing it.

# --- Data Loading (Using the new train-1/test-1 directories) ---
# NOTE: The actual data will be created in the next step.
IMAGE_SIZE = (8, 8)
BATCH_SIZE = 32
DATA_DIR_TRAIN = "train-1"
DATA_DIR_TEST = "test-1"

# The number of classes will be determined by the created directory structure (7 classes based on PDF)
# The code will run after the directories are created.

try:
    train_data = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR_TRAIN,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int',
        shuffle=True,
        seed=seed
    )

    test_data = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR_TEST,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int',
        shuffle=False
    )
except Exception as e:
    print(f"Data loading failed (expected before directory creation): {e}")
    # Create dummy data for model definition if real data loading fails
    # This block is for defining the model structure only before running the full script
    class DummyClassNames:
        def __init__(self):
            self.class_names = ['Healthy', 'Disease_A', 'Disease_B', 'Disease_C', 'Disease_D', 'Disease_E', 'Disease_F']
        def __len__(self):
            return len(self.class_names)
    train_data = DummyClassNames()
    test_data = DummyClassNames()
    
    # Create a dummy input shape for model definition
    input_shape = IMAGE_SIZE + (3,)
    num_classes = len(train_data.class_names)
    
    # Define the model structure based on assignment requirements
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # Use only 1 Conv2D layer: Filters=2, Kernel Size=(8,8)
        layers.Conv2D(2, (8, 8), activation='relu', padding='valid'),
        # Max Pooling is not explicitly removed, but the single Conv2D with 8x8 kernel on 8x8 image
        # will result in a 1x1 output, making Max Pooling redundant/impossible.
        # Output shape: (8 - 8 + 1) x (8 - 8 + 1) x 2 = 1x1x2
        
        layers.Flatten(),
        # The input to the Dense layer will be 1*1*2 = 2
        
        # The assignment says "Dense layer: 8x8x32". This is ambiguous.
        # We will use a standard Dense layer with a reasonable number of units, e.g., 32,
        # as the input to the final classification layer.
        layers.Dense(32, activation='relu'), 
        layers.Dropout(0.3, seed=seed),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Exit here as the script cannot run without data
    import sys
    sys.exit(0)


# --- Normalization ---
train_data = train_data.map(lambda x, y: (x / 255.0, y))
test_data = test_data.map(lambda x, y: (x / 255.0, y))

# --- Model Definition ---
input_shape = IMAGE_SIZE + (3,)
num_classes = len(train_data.class_names)

model = models.Sequential([
    layers.Input(shape=input_shape),

    # Use only 1 Conv2D layer: Filters=2, Kernel Size=(8,8)
    # Output shape: (8 - 8 + 1) x (8 - 8 + 1) x 2 = 1x1x2
    layers.Conv2D(2, (8, 8), activation='relu', padding='valid'),
    
    # Max Pooling is not needed as the output is already 1x1
    # layers.MaxPooling2D((2, 2)), # Removed

    layers.Flatten(),
    # Input to Dense layer is 1*1*2 = 2
    
    # Using 32 units for the hidden Dense layer
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.3, seed=seed),
    layers.Dense(num_classes, activation='softmax')
])


# --- Model Compilation ---
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# --- Model Training ---
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=1, # Changed from 10 to 1
    verbose=1
)


# --- Results and Plotting ---
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('CNN Accuracy for Leaf Disease Classification (Modified)')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('cnn_accuracy_plot.png')
# plt.show() # Disabled for sandbox environment


test_loss, test_acc = model.evaluate(test_data, verbose=0)
print(f"Final Test Accuracy: {test_acc:.4f}")
print("Classes:", train_data.class_names)

# --- Inspection Code from PDF (Optional but good for demonstration) ---
# The PDF includes extensive inspection code for forward/backward pass.
# I will include a simplified version to show the model structure and a single prediction.

print("\n--- Model Summary ---")
model.summary()

print("\n--- Forward Pass Inspection (Single Batch) ---")
for images, labels in test_data.take(1):
    # Get the output of the first Conv2D layer
    conv_layer = model.layers[1]
    conv_model = tf.keras.Model(inputs=model.input, outputs=conv_layer.output)
    
    conv_output = conv_model(images)
    
    print(f"Input Image Batch Shape: {images.shape}")
    print(f"Conv2D Output Shape: {conv_output.shape}")
    
    # Make a prediction
    predictions = model.predict(images)
    predicted_class = np.argmax(predictions[0])
    true_class = labels[0].numpy()
    
    print(f"First Image True Label: {train_data.class_names[true_class]}")
    print(f"First Image Predicted Label: {train_data.class_names[predicted_class]}")
    break
