import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix

# =========================
# Step 1: Load Model
# =========================
model = load_model("./outputs/sign_model.h5")
print("Model loaded from outputs/sign_model.h5")

# =========================
# Step 2: Load Test Data
# =========================
test_df = pd.read_csv("data\sign_mnist_test.csv")
X_test = test_df.iloc[:, 1:].values / 255.0
y_test = test_df.iloc[:, 0].values

X_test = X_test.reshape(-1, 28, 28, 1)
y_test_cat = to_categorical(y_test, num_classes=25)

# =========================
# Step 3: Evaluate Model
# =========================
loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"Test Accuracy: {acc*100:.2f}%")

# Predictions
y_pred = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test_cat, axis=1)

# Classification report
print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# =========================
# Step 4: Confusion Matrix
# =========================
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12,10))
sns.heatmap(cm, annot=False, cmap="Blues")
plt.title("Confusion Matrix - Sign Language Recognition")
plt.xlabel("Predicted")
plt.ylabel("True")

# Save plot
plt.savefig("outputs/confusion_matrix.png")
plt.close()
print("Confusion matrix saved to ../outputs/confusion_matrix.png")

# =========================
# Step 5: Custom Image Testing
# =========================
# Map class indices to letters (A–Z without J and Z)
class_mapping = {
    0:"A", 1:"B", 2:"C", 3:"D", 4:"E", 5:"F", 6:"G", 7:"H",
    8:"I", 9:"K", 10:"L", 11:"M", 12:"N", 13:"O", 14:"P",
    15:"Q", 16:"R", 17:"S", 18:"T", 19:"U", 20:"V", 21:"W",
    22:"X", 23:"Y"
}

def predict_custom(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (28,28))
    img = img.reshape(1,28,28,1) / 255.0
    pred_class = np.argmax(model.predict(img), axis=1)[0]
    letter = class_mapping.get(pred_class, "?")
    print(f"{img_path} → Predicted: {letter} (Class {pred_class})")

# Example: Test your own images
# predict_custom("../data/custom_test/sign_A.png")
# predict_custom("../data/custom_test/sign_B.png")
