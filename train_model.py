<<<<<<< HEAD
# import os
# import re
# import json
# import pickle
# import numpy as np
# import pandas as pd
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, accuracy_score
#
# # === Helper function to normalize symptom names ===
# def normalize_col(s: str) -> str:
#     return re.sub(r'[^a-z0-9]', '', str(s).lower().strip())
#
# # Paths
# os.makedirs('model', exist_ok=True)
# TRAIN_CSV = 'database/Training.csv'
# MODEL_PATH = 'model/random_forest_model.pkl'
# FEATURES_PATH = 'model/feature_columns.pkl'
# LABELENC_PATH = 'model/label_encoder.pkl'
# SYMPTOMMAP_PATH = 'model/symptom_map.json'
#
# # Load data
# print("Loading Training.csv ...")
# df = pd.read_csv(TRAIN_CSV)
#
# # Features & Target
# feature_cols = list(df.columns[:-1])  # symptoms
# label_col = df.columns[-1]           # prognosis
#
# X = df[feature_cols].fillna(0).astype(int)
# y = df[label_col].astype(str).str.strip()
#
# # Encode target labels
# le = LabelEncoder()
# y_encoded = le.fit_transform(y)
#
# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
# )
#
# # Train model
# rf = RandomForestClassifier(
#     n_estimators=500,
#     random_state=42,
#     n_jobs=-1,
#     class_weight='balanced'
# )
# rf.fit(X_train, y_train)
#
# # Evaluate
# y_pred = rf.predict(X_test)
# print("Accuracy:", accuracy_score(y_test, y_pred))
# print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.inverse_transform(np.unique(y_test))))
#
# # Save model and artifacts
# with open(MODEL_PATH, 'wb') as f:
#     pickle.dump(rf, f)
#
# with open(FEATURES_PATH, 'wb') as f:
#     pickle.dump(feature_cols, f)
#
# with open(LABELENC_PATH, 'wb') as f:
#     pickle.dump(le, f)
#
# # Save symptom map for input normalization
# symptom_map = {normalize_col(col): col for col in feature_cols}
# with open(SYMPTOMMAP_PATH, 'w') as f:
#     json.dump(symptom_map, f, indent=2)
#
# print("Training complete. Artifacts saved in 'model/' folder.")
#
#



# train_model.py
import os
import re
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

def normalize_col(s: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(s).lower().strip())

# Paths
os.makedirs('model', exist_ok=True)
TRAIN_CSV = 'database/Training.csv'
MODEL_PATH = 'model/random_forest_model.pkl'
FEATURES_PATH = 'model/feature_columns.pkl'
LABELENC_PATH = 'model/label_encoder.pkl'
SYMPTOMMAP_PATH = 'model/symptom_map.json'

# Load data
print("Loading Training.csv ...")
df = pd.read_csv(TRAIN_CSV)

# Assume last column is prognosis (label)
feature_cols = list(df.columns[:-1])
label_col = df.columns[-1]
print(f"Found {len(feature_cols)} symptom features. Label column: {label_col}")

X = df[feature_cols].fillna(0).astype(int)   # ensure integers 0/1
y = df[label_col].astype(str).str.strip()

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.15, random_state=42, stratify=y_encoded
)

# Train RandomForest
print("Training RandomForestClassifier ...")
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced_subsample'  # helps when classes are imbalanced
)
rf.fit(X_train, y_train)

# Evaluate
y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {acc:.4f}")
print("Classification report:")
print(classification_report(y_test, y_pred, target_names=le.inverse_transform(np.unique(y_test))))

# Show top feature importances
feat_imp = sorted(zip(feature_cols, rf.feature_importances_), key=lambda x: x[1], reverse=True)[:20]
print("Top 20 feature importances (symptom, importance):")
for f, imp in feat_imp:
    print(f, round(imp, 5))

# Save artifacts
print("Saving model and artifacts...")
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(rf, f)

with open(FEATURES_PATH, 'wb') as f:
    pickle.dump(feature_cols, f)

with open(LABELENC_PATH, 'wb') as f:
    pickle.dump(le, f)

# Save normalized symptom map (for inference)
symptom_map = {normalize_col(col): col for col in feature_cols}
with open(SYMPTOMMAP_PATH, 'w') as f:
    json.dump(symptom_map, f, indent=2)

print("Saved artifacts to /model")
print("Done. Please restart your Flask app (main.py) after training.")
=======
# import os
# import re
# import json
# import pickle
# import numpy as np
# import pandas as pd
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.preprocessing import LabelEncoder
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import classification_report, accuracy_score
#
# # === Helper function to normalize symptom names ===
# def normalize_col(s: str) -> str:
#     return re.sub(r'[^a-z0-9]', '', str(s).lower().strip())
#
# # Paths
# os.makedirs('model', exist_ok=True)
# TRAIN_CSV = 'database/Training.csv'
# MODEL_PATH = 'model/random_forest_model.pkl'
# FEATURES_PATH = 'model/feature_columns.pkl'
# LABELENC_PATH = 'model/label_encoder.pkl'
# SYMPTOMMAP_PATH = 'model/symptom_map.json'
#
# # Load data
# print("Loading Training.csv ...")
# df = pd.read_csv(TRAIN_CSV)
#
# # Features & Target
# feature_cols = list(df.columns[:-1])  # symptoms
# label_col = df.columns[-1]           # prognosis
#
# X = df[feature_cols].fillna(0).astype(int)
# y = df[label_col].astype(str).str.strip()
#
# # Encode target labels
# le = LabelEncoder()
# y_encoded = le.fit_transform(y)
#
# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
# )
#
# # Train model
# rf = RandomForestClassifier(
#     n_estimators=500,
#     random_state=42,
#     n_jobs=-1,
#     class_weight='balanced'
# )
# rf.fit(X_train, y_train)
#
# # Evaluate
# y_pred = rf.predict(X_test)
# print("Accuracy:", accuracy_score(y_test, y_pred))
# print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.inverse_transform(np.unique(y_test))))
#
# # Save model and artifacts
# with open(MODEL_PATH, 'wb') as f:
#     pickle.dump(rf, f)
#
# with open(FEATURES_PATH, 'wb') as f:
#     pickle.dump(feature_cols, f)
#
# with open(LABELENC_PATH, 'wb') as f:
#     pickle.dump(le, f)
#
# # Save symptom map for input normalization
# symptom_map = {normalize_col(col): col for col in feature_cols}
# with open(SYMPTOMMAP_PATH, 'w') as f:
#     json.dump(symptom_map, f, indent=2)
#
# print("Training complete. Artifacts saved in 'model/' folder.")
#
#



# train_model.py
import os
import re
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

def normalize_col(s: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(s).lower().strip())

# Paths
os.makedirs('model', exist_ok=True)
TRAIN_CSV = 'database/Training.csv'
MODEL_PATH = 'model/random_forest_model.pkl'
FEATURES_PATH = 'model/feature_columns.pkl'
LABELENC_PATH = 'model/label_encoder.pkl'
SYMPTOMMAP_PATH = 'model/symptom_map.json'

# Load data
print("Loading Training.csv ...")
df = pd.read_csv(TRAIN_CSV)

# Assume last column is prognosis (label)
feature_cols = list(df.columns[:-1])
label_col = df.columns[-1]
print(f"Found {len(feature_cols)} symptom features. Label column: {label_col}")

X = df[feature_cols].fillna(0).astype(int)   # ensure integers 0/1
y = df[label_col].astype(str).str.strip()

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.15, random_state=42, stratify=y_encoded
)

# Train RandomForest
print("Training RandomForestClassifier ...")
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced_subsample'  # helps when classes are imbalanced
)
rf.fit(X_train, y_train)

# Evaluate
y_pred = rf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test accuracy: {acc:.4f}")
print("Classification report:")
print(classification_report(y_test, y_pred, target_names=le.inverse_transform(np.unique(y_test))))

# Show top feature importances
feat_imp = sorted(zip(feature_cols, rf.feature_importances_), key=lambda x: x[1], reverse=True)[:20]
print("Top 20 feature importances (symptom, importance):")
for f, imp in feat_imp:
    print(f, round(imp, 5))

# Save artifacts
print("Saving model and artifacts...")
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(rf, f)

with open(FEATURES_PATH, 'wb') as f:
    pickle.dump(feature_cols, f)

with open(LABELENC_PATH, 'wb') as f:
    pickle.dump(le, f)

# Save normalized symptom map (for inference)
symptom_map = {normalize_col(col): col for col in feature_cols}
with open(SYMPTOMMAP_PATH, 'w') as f:
    json.dump(symptom_map, f, indent=2)

print("Saved artifacts to /model")
print("Done. Please restart your Flask app (main.py) after training.")
>>>>>>> fdb6395 (Initial commit)
