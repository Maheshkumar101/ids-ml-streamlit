import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
import numpy as np

# Create a small synthetic dataset for testing
X, y = make_classification(n_samples=1000, n_features=5, n_redundant=0, random_state=42)
feature_names = [f"f{i}" for i in range(X.shape[1])]

# Train a RandomForest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# Save model and feature names
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)

print("✅ Test model created and saved!")
print("📊 Model trained with features:", feature_names)
