import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from model import create_model

# =========================
# Step 1: Load & Prepare Data
# =========================
train_df = pd.read_csv("data\sign_mnist_test.csv")

X = train_df.iloc[:, 1:].values / 255.0
y = train_df.iloc[:, 0].values

X = X.reshape(-1, 28, 28, 1)
y = to_categorical(y, num_classes=25)

# Train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# Step 2: Build Model
# =========================
model = create_model()

# =========================
# Step 3: Train Model
# =========================
history = model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=128,
    validation_data=(X_val, y_val),
    verbose=1
)

# Save trained model
model.save("outputs/sign_model.h5")
print(" Model saved to ../outputs/sign_model.h5")


# =========================
# Step 4: Plot Accuracy & Loss
# =========================
plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy')
plt.legend()

# Loss
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()

plt.tight_layout()
plt.savefig("outputs/accuracy_loss_plot.png")
plt.show()
print("📊 Training curves saved to outputs/accuracy_loss_plot.png")
