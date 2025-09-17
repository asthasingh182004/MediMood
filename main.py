<<<<<<< HEAD
# import os
# import pickle
# import numpy as np
# import pandas as pd
# from flask import Flask, request, render_template
# from textblob import TextBlob
# from sklearn.preprocessing import LabelEncoder
#
# # Initialize Flask App
# app = Flask(__name__)
#
# # ===== SYMPTOM MODEL LOADING =====
# model_path = os.path.join('model', 'random_forest_model.pkl')
# with open(model_path, 'rb') as file:
#     model = pickle.load(file)
#
# # Load supporting data
# description = pd.read_csv('database/description.csv')
# precautions = pd.read_csv('database/precautions_df.csv')
# medications = pd.read_csv('database/medications.csv')
# diets = pd.read_csv('database/diets.csv')
# workout = pd.read_csv('database/workout_df.csv')
#
# # Load symptom list
# data = pd.read_csv('database/Training.csv')
# symptom_columns = data.columns[:-1]
# symptom_map = {col.lower().replace("-", "").replace("_", ""): col for col in symptom_columns}
#
# # Label Encoder
# le = LabelEncoder()
# le.fit(data['prognosis'])
#
# # ===== SYMPTOM FUNCTIONS =====
# def normalize_input(symptom_list):
#     normalized = []
#     for s in symptom_list:
#         key = s.lower().replace("-", "").replace("_", "")
#         if key in symptom_map:
#             normalized.append(symptom_map[key])
#     return normalized
#
# def predict_disease(symptom_inputs):
#     normalized_symptoms = normalize_input(symptom_inputs)
#     input_vector = [0] * len(symptom_columns)
#     for symptom in normalized_symptoms:
#         input_vector[list(symptom_columns).index(symptom)] = 1
#     pred_encoded = model.predict([input_vector])[0]
#     return le.inverse_transform([pred_encoded])[0]
#
# def get_recommendations(disease):
#     desc = description[description['Disease'] == disease]['Description'].values
#     pre = precautions[precautions['Disease'] == disease][['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']].values
#     med = medications[medications['Disease'] == disease]['Medication'].values
#     diet = diets[diets['Disease'] == disease]['Diet'].values
#     wrk = workout[workout['disease'] == disease]['workout'].values
#
#     return {
#         'description': desc[0] if len(desc) else 'No description available',
#         'precautions': pre[0] if len(pre) else [],
#         'medications': med if len(med) else [],
#         'diet': diet if len(diet) else [],
#         'workout': wrk if len(wrk) else []
#     }
#
# # ===== MOOD ANALYSIS FUNCTION =====
# def analyze_mood(user_text):
#     sentiment = TextBlob(user_text).sentiment.polarity
#     if sentiment > 0.1:
#         return "You're in a great mood! Try a fun workout or go outdoors."
#     elif sentiment < -0.1:
#         return "Seems like you're feeling low. Go for a short walk, do deep breathing, or listen to uplifting music."
#     else:
#         return "Your mood seems neutral. Try some light stretching or spend time on a hobby."
#
# # ===== ROUTES =====
# @app.route('/')
# def index():
#     return render_template('index.html')
#
# @app.route('/predict', methods=['POST'])
# def predict():
#     symptoms_input = request.form.get('symptoms')
#     symptom_list = [s.strip() for s in symptoms_input.split(',')]
#     predicted_disease = predict_disease(symptom_list)
#     recommendations = get_recommendations(predicted_disease)
#
#     return render_template(
#         'result.html',
#         disease=predicted_disease,
#         description=recommendations['description'],
#         precautions=recommendations['precautions'],
#         medications=recommendations['medications'],
#         diet=recommendations['diet'],
#         workout=recommendations['workout']
#     )
#
# @app.route('/predict_mood', methods=['POST'])
# def predict_mood():
#     mood_input = request.form.get('mood')
#     suggestion = analyze_mood(mood_input)
#     return render_template('mood_result.html', mood_text=mood_input, suggestion=suggestion)
#
# @app.route('/About')
# def about():
#     return render_template('about.html')
#
# @app.route('/Contact')
# def contact():
#     return render_template('contact.html')
#
# @app.route('/Developer')
# def developer():
#     return render_template('developer.html')
#
# @app.route('/Blog')
# def blog():
#     return render_template('blog.html')
#
# if __name__ == '__main__':
#     app.run(debug=True)
#
#
#
#
#
#
#
#


# main.py
import os
import re
import json
import pickle
import difflib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template
from textblob import TextBlob

# ---------- Helpers ----------
def normalize_key(s: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(s).lower().strip())

def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

# ---------- App & artifacts ----------
app = Flask(__name__)

# Model artifact paths (created by train_model.py)
MODEL_PATH = os.path.join('model', 'random_forest_model.pkl')
FEATURES_PATH = os.path.join('model', 'feature_columns.pkl')
LABELENC_PATH = os.path.join('model', 'label_encoder.pkl')
SYMPTOMMAP_PATH = os.path.join('model', 'symptom_map.json')

# Load artifacts
model = load_pickle(MODEL_PATH)
feature_columns = load_pickle(FEATURES_PATH)   # list of columns in training order
label_encoder = load_pickle(LABELENC_PATH)     # LabelEncoder instance
with open(SYMPTOMMAP_PATH, 'r') as f:
    symptom_map = json.load(f)   # normalized_key -> original column name

# Load supporting CSVs and normalize disease names for robust matching
def load_and_normalize(path, disease_col_name='Disease'):
    df = pd.read_csv(path)
    df[disease_col_name] = df[disease_col_name].astype(str).str.strip()
    df['disease_norm'] = df[disease_col_name].str.lower().str.strip()
    return df

description_df = load_and_normalize('database/description.csv', disease_col_name='Disease')
precautions_df = load_and_normalize('database/precautions_df.csv', disease_col_name='Disease')
medications_df = load_and_normalize('database/medications.csv', disease_col_name='Disease')
diets_df = load_and_normalize('database/diets.csv', disease_col_name='Disease')
workout_df = pd.read_csv('database/workout_df.csv')
# workout_df may have 'disease' column name instead of 'Disease'
if 'Disease' in workout_df.columns:
    workout_df['disease_norm'] = workout_df['Disease'].astype(str).str.lower().str.strip()
else:
    workout_df['disease_norm'] = workout_df['disease'].astype(str).str.lower().str.strip()

# ---------- Symptom mapping (exact + fuzzy) ----------
def map_user_symptoms(symptom_list, cutoff=0.65):
    mapped = []
    unmatched = []
    mapping_details = []
    keys = list(symptom_map.keys())

    for s in symptom_list:
        s_norm = normalize_key(s)
        if s_norm in symptom_map:
            mapped_col = symptom_map[s_norm]
            mapped.append(mapped_col)
            mapping_details.append((s, mapped_col, 'exact'))
        else:
            # fuzzy match
            candidates = difflib.get_close_matches(s_norm, keys, n=1, cutoff=cutoff)
            if candidates:
                mapped_col = symptom_map[candidates[0]]
                mapped.append(mapped_col)
                mapping_details.append((s, mapped_col, f'fuzzy:{candidates[0]}'))
            else:
                unmatched.append(s)
                mapping_details.append((s, None, None))

    # dedupe preserving order
    seen = set()
    mapped_dedup = []
    for m in mapped:
        if m not in seen:
            seen.add(m)
            mapped_dedup.append(m)

    return mapped_dedup, unmatched, mapping_details

# ---------- Prediction ----------
def predict_top_diseases(mapped_columns, top_n=3, prob_threshold=0.01):
    # Build DataFrame matching the training feature order
    input_vector = {col: 0 for col in feature_columns}
    for col in mapped_columns:
        if col in input_vector:
            input_vector[col] = 1

    input_df = pd.DataFrame([input_vector], columns=feature_columns)

    # Try predict_proba
    try:
        probs = model.predict_proba(input_df)[0]  # array with prob per encoded class
        # Map encoded classes to disease labels
        try:
            class_labels = label_encoder.inverse_transform(model.classes_)
        except Exception:
            # fallback: convert classes to strings
            class_labels = [str(c) for c in model.classes_]

        pairs = sorted(zip(class_labels, probs), key=lambda x: x[1], reverse=True)
        top = [(d, float(p)) for d, p in pairs if p >= prob_threshold][:top_n]
        return top
    except Exception:
        # fallback to single prediction
        y_pred = model.predict(input_df)[0]
        try:
            label = label_encoder.inverse_transform([y_pred])[0]
        except Exception:
            label = str(y_pred)
        return [(label, 1.0)]

# ---------- Gather recommendations ----------
def gather_recommendations(top_disease_probs):
    agg = {
        'description': None,
        'precautions': [],
        'medications': [],
        'diet': [],
        'workout': []
    }

    for disease, prob in top_disease_probs:
        dnorm = str(disease).lower().strip()

        # Description
        r = description_df[description_df['disease_norm'] == dnorm]
        if not r.empty and agg['description'] is None:
            agg['description'] = r.iloc[0].get('Description', None)

        # Precautions
        r = precautions_df[precautions_df['disease_norm'] == dnorm]
        if not r.empty:
            # combine precaution columns if present
            for col in ['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']:
                if col in r.columns:
                    val = r.iloc[0].get(col)
                    if pd.notna(val) and val not in agg['precautions']:
                        agg['precautions'].append(val)

        # Medications
        r = medications_df[medications_df['disease_norm'] == dnorm]
        if not r.empty and 'Medication' in r.columns:
            meds = r['Medication'].astype(str).tolist()
            for item in meds:
                for piece in [p.strip() for p in item.split(',') if p.strip()]:
                    if piece not in agg['medications']:
                        agg['medications'].append(piece)

        # Diet
        r = diets_df[diets_df['disease_norm'] == dnorm]
        if not r.empty and 'Diet' in r.columns:
            diets = r['Diet'].astype(str).tolist()
            for d in diets:
                for piece in [p.strip() for p in d.split(',') if p.strip()]:
                    if piece not in agg['diet']:
                        agg['diet'].append(piece)

        # Workout
        r = workout_df[workout_df['disease_norm'] == dnorm]
        if not r.empty and 'workout' in r.columns:
            wk = r['workout'].astype(str).tolist()
            for w in wk:
                if w not in agg['workout']:
                    agg['workout'].append(w)

    if not agg['description']:
        agg['description'] = "No description available. Please consult a doctor for an accurate diagnosis."

    return agg

# ---------- Mood analyzer (unchanged) ----------
def analyze_mood(user_text):
    sentiment = TextBlob(user_text).sentiment.polarity
    if sentiment > 0.1:
        return "You're in a great mood! Try a fun workout or go outdoors."
    elif sentiment < -0.1:
        return "Seems like you're feeling low. Go for a short walk, do deep breathing, or listen to uplifting music."
    else:
        return "Your mood seems neutral. Try some light stretching or spend time on a hobby."

# ---------- Routes ----------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    symptoms_input = request.form.get('symptoms', '')
    if not symptoms_input.strip():
        return render_template('result.html', error="Please enter at least one symptom (comma separated).")

    symptom_list = [s.strip() for s in symptoms_input.split(',') if s.strip()]
    mapped_cols, unmatched, mapping_details = map_user_symptoms(symptom_list, cutoff=0.65)

    if not mapped_cols:
        return render_template('result.html', error="None of the entered symptoms matched our symptom vocabulary. Try common terms (e.g., 'fever', 'itching').",
                               unmatched=unmatched, mapping_details=mapping_details)

    top_disease_probs = predict_top_diseases(mapped_cols, top_n=3, prob_threshold=0.01)
    recommendations = gather_recommendations(top_disease_probs)

    return render_template(
        'result.html',
        disease_probs=top_disease_probs,
        description=recommendations['description'],
        precautions=recommendations['precautions'],
        medications=recommendations['medications'],
        diet=recommendations['diet'],
        workout=recommendations['workout'],
        unmatched=unmatched,
        mapping_details=mapping_details
    )

@app.route('/predict_mood', methods=['POST'])
def predict_mood_route():
    mood_input = request.form.get('mood', '')
    suggestion = analyze_mood(mood_input)
    return render_template('mood_result.html', mood_text=mood_input, suggestion=suggestion)

@app.route('/About')
def about():
    return render_template('about.html')

@app.route('/Contact')
def contact():
    return render_template('contact.html')

@app.route('/Developer')
def developer():
    return render_template('developer.html')

@app.route('/Blog')
def blog():
    return render_template('blog.html')

if __name__ == '__main__':
    app.run(debug=True)
=======
# import os
# import pickle
# import numpy as np
# import pandas as pd
# from flask import Flask, request, render_template
# from textblob import TextBlob
# from sklearn.preprocessing import LabelEncoder
#
# # Initialize Flask App
# app = Flask(__name__)
#
# # ===== SYMPTOM MODEL LOADING =====
# model_path = os.path.join('model', 'random_forest_model.pkl')
# with open(model_path, 'rb') as file:
#     model = pickle.load(file)
#
# # Load supporting data
# description = pd.read_csv('database/description.csv')
# precautions = pd.read_csv('database/precautions_df.csv')
# medications = pd.read_csv('database/medications.csv')
# diets = pd.read_csv('database/diets.csv')
# workout = pd.read_csv('database/workout_df.csv')
#
# # Load symptom list
# data = pd.read_csv('database/Training.csv')
# symptom_columns = data.columns[:-1]
# symptom_map = {col.lower().replace("-", "").replace("_", ""): col for col in symptom_columns}
#
# # Label Encoder
# le = LabelEncoder()
# le.fit(data['prognosis'])
#
# # ===== SYMPTOM FUNCTIONS =====
# def normalize_input(symptom_list):
#     normalized = []
#     for s in symptom_list:
#         key = s.lower().replace("-", "").replace("_", "")
#         if key in symptom_map:
#             normalized.append(symptom_map[key])
#     return normalized
#
# def predict_disease(symptom_inputs):
#     normalized_symptoms = normalize_input(symptom_inputs)
#     input_vector = [0] * len(symptom_columns)
#     for symptom in normalized_symptoms:
#         input_vector[list(symptom_columns).index(symptom)] = 1
#     pred_encoded = model.predict([input_vector])[0]
#     return le.inverse_transform([pred_encoded])[0]
#
# def get_recommendations(disease):
#     desc = description[description['Disease'] == disease]['Description'].values
#     pre = precautions[precautions['Disease'] == disease][['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']].values
#     med = medications[medications['Disease'] == disease]['Medication'].values
#     diet = diets[diets['Disease'] == disease]['Diet'].values
#     wrk = workout[workout['disease'] == disease]['workout'].values
#
#     return {
#         'description': desc[0] if len(desc) else 'No description available',
#         'precautions': pre[0] if len(pre) else [],
#         'medications': med if len(med) else [],
#         'diet': diet if len(diet) else [],
#         'workout': wrk if len(wrk) else []
#     }
#
# # ===== MOOD ANALYSIS FUNCTION =====
# def analyze_mood(user_text):
#     sentiment = TextBlob(user_text).sentiment.polarity
#     if sentiment > 0.1:
#         return "You're in a great mood! Try a fun workout or go outdoors."
#     elif sentiment < -0.1:
#         return "Seems like you're feeling low. Go for a short walk, do deep breathing, or listen to uplifting music."
#     else:
#         return "Your mood seems neutral. Try some light stretching or spend time on a hobby."
#
# # ===== ROUTES =====
# @app.route('/')
# def index():
#     return render_template('index.html')
#
# @app.route('/predict', methods=['POST'])
# def predict():
#     symptoms_input = request.form.get('symptoms')
#     symptom_list = [s.strip() for s in symptoms_input.split(',')]
#     predicted_disease = predict_disease(symptom_list)
#     recommendations = get_recommendations(predicted_disease)
#
#     return render_template(
#         'result.html',
#         disease=predicted_disease,
#         description=recommendations['description'],
#         precautions=recommendations['precautions'],
#         medications=recommendations['medications'],
#         diet=recommendations['diet'],
#         workout=recommendations['workout']
#     )
#
# @app.route('/predict_mood', methods=['POST'])
# def predict_mood():
#     mood_input = request.form.get('mood')
#     suggestion = analyze_mood(mood_input)
#     return render_template('mood_result.html', mood_text=mood_input, suggestion=suggestion)
#
# @app.route('/About')
# def about():
#     return render_template('about.html')
#
# @app.route('/Contact')
# def contact():
#     return render_template('contact.html')
#
# @app.route('/Developer')
# def developer():
#     return render_template('developer.html')
#
# @app.route('/Blog')
# def blog():
#     return render_template('blog.html')
#
# if __name__ == '__main__':
#     app.run(debug=True)
#
#
#
#
#
#
#
#


# main.py
import os
import re
import json
import pickle
import difflib
import numpy as np
import pandas as pd
from flask import Flask, request, render_template
from textblob import TextBlob

# ---------- Helpers ----------
def normalize_key(s: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(s).lower().strip())

def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

# ---------- App & artifacts ----------
app = Flask(__name__)

# Model artifact paths (created by train_model.py)
MODEL_PATH = os.path.join('model', 'random_forest_model.pkl')
FEATURES_PATH = os.path.join('model', 'feature_columns.pkl')
LABELENC_PATH = os.path.join('model', 'label_encoder.pkl')
SYMPTOMMAP_PATH = os.path.join('model', 'symptom_map.json')

# Load artifacts
model = load_pickle(MODEL_PATH)
feature_columns = load_pickle(FEATURES_PATH)   # list of columns in training order
label_encoder = load_pickle(LABELENC_PATH)     # LabelEncoder instance
with open(SYMPTOMMAP_PATH, 'r') as f:
    symptom_map = json.load(f)   # normalized_key -> original column name

# Load supporting CSVs and normalize disease names for robust matching
def load_and_normalize(path, disease_col_name='Disease'):
    df = pd.read_csv(path)
    df[disease_col_name] = df[disease_col_name].astype(str).str.strip()
    df['disease_norm'] = df[disease_col_name].str.lower().str.strip()
    return df

description_df = load_and_normalize('database/description.csv', disease_col_name='Disease')
precautions_df = load_and_normalize('database/precautions_df.csv', disease_col_name='Disease')
medications_df = load_and_normalize('database/medications.csv', disease_col_name='Disease')
diets_df = load_and_normalize('database/diets.csv', disease_col_name='Disease')
workout_df = pd.read_csv('database/workout_df.csv')
# workout_df may have 'disease' column name instead of 'Disease'
if 'Disease' in workout_df.columns:
    workout_df['disease_norm'] = workout_df['Disease'].astype(str).str.lower().str.strip()
else:
    workout_df['disease_norm'] = workout_df['disease'].astype(str).str.lower().str.strip()

# ---------- Symptom mapping (exact + fuzzy) ----------
def map_user_symptoms(symptom_list, cutoff=0.65):
    mapped = []
    unmatched = []
    mapping_details = []
    keys = list(symptom_map.keys())

    for s in symptom_list:
        s_norm = normalize_key(s)
        if s_norm in symptom_map:
            mapped_col = symptom_map[s_norm]
            mapped.append(mapped_col)
            mapping_details.append((s, mapped_col, 'exact'))
        else:
            # fuzzy match
            candidates = difflib.get_close_matches(s_norm, keys, n=1, cutoff=cutoff)
            if candidates:
                mapped_col = symptom_map[candidates[0]]
                mapped.append(mapped_col)
                mapping_details.append((s, mapped_col, f'fuzzy:{candidates[0]}'))
            else:
                unmatched.append(s)
                mapping_details.append((s, None, None))

    # dedupe preserving order
    seen = set()
    mapped_dedup = []
    for m in mapped:
        if m not in seen:
            seen.add(m)
            mapped_dedup.append(m)

    return mapped_dedup, unmatched, mapping_details

# ---------- Prediction ----------
def predict_top_diseases(mapped_columns, top_n=3, prob_threshold=0.01):
    # Build DataFrame matching the training feature order
    input_vector = {col: 0 for col in feature_columns}
    for col in mapped_columns:
        if col in input_vector:
            input_vector[col] = 1

    input_df = pd.DataFrame([input_vector], columns=feature_columns)

    # Try predict_proba
    try:
        probs = model.predict_proba(input_df)[0]  # array with prob per encoded class
        # Map encoded classes to disease labels
        try:
            class_labels = label_encoder.inverse_transform(model.classes_)
        except Exception:
            # fallback: convert classes to strings
            class_labels = [str(c) for c in model.classes_]

        pairs = sorted(zip(class_labels, probs), key=lambda x: x[1], reverse=True)
        top = [(d, float(p)) for d, p in pairs if p >= prob_threshold][:top_n]
        return top
    except Exception:
        # fallback to single prediction
        y_pred = model.predict(input_df)[0]
        try:
            label = label_encoder.inverse_transform([y_pred])[0]
        except Exception:
            label = str(y_pred)
        return [(label, 1.0)]

# ---------- Gather recommendations ----------
def gather_recommendations(top_disease_probs):
    agg = {
        'description': None,
        'precautions': [],
        'medications': [],
        'diet': [],
        'workout': []
    }

    for disease, prob in top_disease_probs:
        dnorm = str(disease).lower().strip()

        # Description
        r = description_df[description_df['disease_norm'] == dnorm]
        if not r.empty and agg['description'] is None:
            agg['description'] = r.iloc[0].get('Description', None)

        # Precautions
        r = precautions_df[precautions_df['disease_norm'] == dnorm]
        if not r.empty:
            # combine precaution columns if present
            for col in ['Precaution_1', 'Precaution_2', 'Precaution_3', 'Precaution_4']:
                if col in r.columns:
                    val = r.iloc[0].get(col)
                    if pd.notna(val) and val not in agg['precautions']:
                        agg['precautions'].append(val)

        # Medications
        r = medications_df[medications_df['disease_norm'] == dnorm]
        if not r.empty and 'Medication' in r.columns:
            meds = r['Medication'].astype(str).tolist()
            for item in meds:
                for piece in [p.strip() for p in item.split(',') if p.strip()]:
                    if piece not in agg['medications']:
                        agg['medications'].append(piece)

        # Diet
        r = diets_df[diets_df['disease_norm'] == dnorm]
        if not r.empty and 'Diet' in r.columns:
            diets = r['Diet'].astype(str).tolist()
            for d in diets:
                for piece in [p.strip() for p in d.split(',') if p.strip()]:
                    if piece not in agg['diet']:
                        agg['diet'].append(piece)

        # Workout
        r = workout_df[workout_df['disease_norm'] == dnorm]
        if not r.empty and 'workout' in r.columns:
            wk = r['workout'].astype(str).tolist()
            for w in wk:
                if w not in agg['workout']:
                    agg['workout'].append(w)

    if not agg['description']:
        agg['description'] = "No description available. Please consult a doctor for an accurate diagnosis."

    return agg

# ---------- Mood analyzer (unchanged) ----------
def analyze_mood(user_text):
    sentiment = TextBlob(user_text).sentiment.polarity
    if sentiment > 0.1:
        return "You're in a great mood! Try a fun workout or go outdoors."
    elif sentiment < -0.1:
        return "Seems like you're feeling low. Go for a short walk, do deep breathing, or listen to uplifting music."
    else:
        return "Your mood seems neutral. Try some light stretching or spend time on a hobby."

# ---------- Routes ----------
@app.route('/')
def landing():
    return render_template('landing.html')

# Home (old index.html)
@app.route('/home')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    symptoms_input = request.form.get('symptoms', '')
    if not symptoms_input.strip():
        return render_template('result.html', error="Please enter at least one symptom (comma separated).")

    symptom_list = [s.strip() for s in symptoms_input.split(',') if s.strip()]
    mapped_cols, unmatched, mapping_details = map_user_symptoms(symptom_list, cutoff=0.65)

    if not mapped_cols:
        return render_template('result.html', error="None of the entered symptoms matched our symptom vocabulary. Try common terms (e.g., 'fever', 'itching').",
                               unmatched=unmatched, mapping_details=mapping_details)

    top_disease_probs = predict_top_diseases(mapped_cols, top_n=3, prob_threshold=0.01)
    recommendations = gather_recommendations(top_disease_probs)

    return render_template(
        'result.html',
        disease_probs=top_disease_probs,
        description=recommendations['description'],
        precautions=recommendations['precautions'],
        medications=recommendations['medications'],
        diet=recommendations['diet'],
        workout=recommendations['workout'],
        unmatched=unmatched,
        mapping_details=mapping_details
    )

@app.route('/predict_mood', methods=['POST'])
def predict_mood_route():
    mood_input = request.form.get('mood', '')
    suggestion = analyze_mood(mood_input)
    return render_template('mood_result.html', mood_text=mood_input, suggestion=suggestion)

@app.route('/About')
def about():
    return render_template('about.html')

@app.route('/Contact')
def contact():
    return render_template('contact.html')

@app.route('/Developer')
def developer():
    return render_template('developer.html')

@app.route('/Blog')
def blog():
    return render_template('blog.html')

if __name__ == '__main__':
    app.run(debug=True)
>>>>>>> fdb6395 (Initial commit)
