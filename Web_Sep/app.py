# from flask import Flask, request, render_template
# import pickle
# import numpy as np
# import pandas as pd
# import spacy
# import re
# import os
# import pdfplumber

# # Initialize Flask app
# app = Flask(__name__)

# # Load spaCy model
# nlp = spacy.load("en_core_web_sm")

# # Load models from pickle files
# model_files = {
#     'catboost': 'catboost_model.pkl',
#     'xgb': 'xgb_model.pkl',
#     'rf': 'rf_model.pkl',
#     'meta_learner_blend': 'meta_learner_blend_model.pkl'
# }

# # Load each model
# catboost = pickle.load(open(model_files['catboost'], 'rb'))
# xgb = pickle.load(open(model_files['xgb'], 'rb'))
# rf = pickle.load(open(model_files['rf'], 'rb'))
# meta_learner_blend = pickle.load(open(model_files['meta_learner_blend'], 'rb'))

# # Feature names
# feature_names = [
#     'HospAdmTime', 'Age', 'ICULOS', 'Hour', 'HR', 'PatientID', 'DBP', 'SBP',
#     'Resp', 'Temp', 'MAP', 'Unit2', 'O2Sat', 'Gender',
#     'Unit1', 'FiO2', 'EtCO2'
# ]

# # Safe extraction helper function
# def safe_extract(pattern, text, default=0.0, is_float=False):
#     match = re.search(pattern, text)
#     if match:
#         value = match.group(1)
#         return float(value) if is_float else int(value) if value.isdigit() else value
#     else:
#         print(f"Pattern not found: {pattern}")
#         return default

# # Extract features from summary text
# def extract_features_from_summary(summary_text):
#     extracted_data = {name: 0 for name in feature_names}

#     # Extract features
#     extracted_data['PatientID'] = safe_extract(r'Patient\s+(\d+)', summary_text, is_float=False)
#     extracted_data['HospAdmTime'] = -safe_extract(r'admitted to the ICU (\d+\.?\d*) hours', summary_text, is_float=True)
#     extracted_data['Age'] = safe_extract(r'(\d+)-year-old', summary_text, is_float=False)
#     extracted_data['ICULOS'] = safe_extract(r'spent\s+(\d+\.?\d*)\s+hours', summary_text, is_float=True)
#     extracted_data['Hour'] = safe_extract(r'data collected at the (\d+)', summary_text, is_float=False)
#     extracted_data['HR'] = safe_extract(r'heart rate[\w\s]*?(\d+\.?\d*)\s?bpm', summary_text, is_float=True)
#     extracted_data['DBP'] = safe_extract(r'diastolic blood pressure[\w\s]*?(\d+\.?\d*)\s?mmHg', summary_text, is_float=False)
#     extracted_data['SBP'] = safe_extract(r'systolic blood pressure[\w\s]*?(\d+\.?\d*)\s?mmHg', summary_text, is_float=False)
#     extracted_data['Resp'] = safe_extract(r'respiratory rate[\w\s]*?(\d+)\s?breaths', summary_text, is_float=False)
#     extracted_data['Temp'] = safe_extract(r'body temperature[\w\s]*?(\d+\.?\d*)\s?°C', summary_text, is_float=True)
#     extracted_data['MAP'] = safe_extract(r'mean arterial pressure[\w\s]*?(\d+\.?\d*)\s?mmHg', summary_text, is_float=True)
#     extracted_data['O2Sat'] = safe_extract(r'oxygen saturation[\w\s]*?(\d+)\s?%', summary_text, is_float=False)
#     extracted_data['Unit2'] = 0 if 'not Unit 2' in summary_text else 1
#     extracted_data['Gender'] = 0 if 'female' in summary_text else 1
#     extracted_data['Unit1'] = 1 if 'admitted to Unit 1' in summary_text else 0
#     extracted_data['FiO2'] = safe_extract(r'fraction of inspired oxygen[\w\s]*?(\d+\.?\d*)', summary_text, is_float=True)
#     extracted_data['EtCO2'] = safe_extract(r'end-tidal CO2[\w\s]*?(\d+\.?\d*)\s?mmHg', summary_text, is_float=True)

#     return [extracted_data[key] for key in feature_names]

# # Extract features from PDF
# def extract_features_from_pdf(pdf_path):
#     extracted_data = {name: 0 for name in feature_names}

#     try:
#         with pdfplumber.open(pdf_path) as pdf:
#             text = pdf.pages[0].extract_text()

#         # Extract features
#         extracted_data['PatientID'] = safe_extract(r'Patient\s+(\d+)', text, is_float=False)
#         extracted_data['HospAdmTime'] = -safe_extract(r'admitted to the ICU (\d+\.?\d*) hours', text, is_float=True)
#         extracted_data['Age'] = safe_extract(r'(\d+)-year-old', text, is_float=False)
#         extracted_data['ICULOS'] = safe_extract(r'spent\s+(\d+\.?\d*)\s+hours', text, is_float=True)
#         extracted_data['Hour'] = safe_extract(r'data collected at the (\d+)', text, is_float=False)
#         extracted_data['HR'] = safe_extract(r'heart rate[\w\s]*?(\d+\.?\d*)\s?bpm', text, is_float=True)
#         extracted_data['DBP'] = safe_extract(r'diastolic blood pressure[\w\s]*?(\d+\.?\d*)\s?mmHg', text, is_float=False)
#         extracted_data['SBP'] = safe_extract(r'systolic blood pressure[\w\s]*?(\d+\.?\d*)\s?mmHg', text, is_float=False)
#         extracted_data['Resp'] = safe_extract(r'respiratory rate[\w\s]*?(\d+)\s?breaths', text, is_float=False)
#         extracted_data['Temp'] = safe_extract(r'body temperature[\w\s]*?(\d+\.?\d*)\s?°C', text, is_float=True)
#         extracted_data['MAP'] = safe_extract(r'mean arterial pressure[\w\s]*?(\d+\.?\d*)\s?mmHg', text, is_float=True)
#         extracted_data['O2Sat'] = safe_extract(r'oxygen saturation[\w\s]*?(\d+)\s?%', text, is_float=False)
#         extracted_data['Unit2'] = 0 if 'not Unit 2' in text else 1
#         extracted_data['Gender'] = 0 if 'female' in text else 1
#         extracted_data['Unit1'] = 1 if 'admitted to Unit 1' in text else 0
#         extracted_data['FiO2'] = safe_extract(r'fraction of inspired oxygen[\w\s]*?(\d+\.?\d*)', text, is_float=True)
#         extracted_data['EtCO2'] = safe_extract(r'end-tidal CO2[\w\s]*?(\d+\.?\d*)\s?mmHg', text, is_float=True)
#     except Exception as e:
#         print(f"Error processing PDF: {e}")

#     return [extracted_data[key] for key in feature_names]

# # Predict sepsis function
# def predict_sepsis(features):
#     input_data = pd.DataFrame([features], columns=feature_names)
#     input_data = input_data.apply(pd.to_numeric, errors='coerce')

#     # Predictions from models
#     preds_catboost = catboost.predict_proba(input_data)[:, 1]
#     preds_xgb = xgb.predict_proba(input_data)[:, 1]
#     preds_rf = rf.predict_proba(input_data)[:, 1]

#     preds_blend = np.column_stack((preds_catboost, preds_xgb, preds_rf))

#     final_prediction = meta_learner_blend.predict(preds_blend)[0]
#     return 'Yes' if final_prediction == 1 else 'No'

# # Flask route
# @app.route('/', methods=['GET', 'POST'])
# def index():
#     prediction = None
#     if request.method == 'POST':
#         try:
#             summary_text = request.form.get('summary_text')
#             if summary_text:
#                 user_features = extract_features_from_summary(summary_text)
#                 prediction = predict_sepsis(user_features)
#             else:
#                 pdf_file = request.files.get('pdf_file')
#                 if pdf_file:
#                     upload_folder = 'uploads'
#                     os.makedirs(upload_folder, exist_ok=True)
#                     pdf_path = os.path.join(upload_folder, pdf_file.filename)
#                     pdf_file.save(pdf_path)
#                     user_features = extract_features_from_pdf(pdf_path)
#                     prediction = predict_sepsis(user_features)
#                     os.remove(pdf_path)  # Clean up the uploaded PDF
#         except Exception as e:
#             print(f"Error during prediction: {e}")

#     return render_template('fl.html', prediction=prediction)

# # Run Flask app
# if __name__ == '__main__':
#     app.run(debug=True)



from flask import Flask, request, render_template
import pickle
import numpy as np
import pandas as pd
import spacy
import re
import os
import pdfplumber

# Initialize Flask app
app = Flask(__name__)

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Load models from pickle files
model_files = {
    'catboost': 'catboost_model.pkl',
    'xgb': 'xgb_model.pkl',
    'rf': 'rf_model.pkl',
    'meta_learner_blend': 'meta_learner_blend_model.pkl'
}

# Load each model
catboost = pickle.load(open(model_files['catboost'], 'rb'))
xgb = pickle.load(open(model_files['xgb'], 'rb'))
rf = pickle.load(open(model_files['rf'], 'rb'))
meta_learner_blend = pickle.load(open(model_files['meta_learner_blend'], 'rb'))

# Feature names
feature_names = [
    'HospAdmTime', 'Age', 'ICULOS', 'Hour', 'HR', 'PatientID', 'DBP', 'SBP',
    'Resp', 'Temp', 'MAP', 'Unit2', 'O2Sat', 'Gender',
    'Unit1', 'FiO2', 'EtCO2'
]

# Safe extraction helper function
def safe_extract(pattern, text, default=0.0, is_float=False):
    match = re.search(pattern, text)
    if match:
        value = match.group(1)
        return float(value) if is_float else int(value) if value.isdigit() else value
    else:
        return default

# Extract features from summary text
def extract_features_from_summary(summary_text):
    doc = nlp(summary_text)
    extracted_data = {name: 0 for name in feature_names}

    extracted_data['Age'] = safe_extract(r'(\d+\.?\d*)-year-old', summary_text, is_float=True)
    extracted_data['HospAdmTime'] = -safe_extract(r'admitted to the ICU (\d+\.?\d*) hours', summary_text, is_float=True)
    extracted_data['ICULOS'] = safe_extract(r'spent\s+(\d+\.?\d*)\s+hours', summary_text, is_float=True)
    extracted_data['Hour'] = safe_extract(r'data collected at the (\d+)', summary_text, is_float=False)
    extracted_data['HR'] = safe_extract(r'heart rate[\w\s]*?(\d+\.?\d*)\s?bpm', summary_text, is_float=True)
    extracted_data['DBP'] = safe_extract(r'diastolic blood pressure[\w\s]*?(\d+\.?\d*)\s?mmHg', summary_text, is_float=True)
    extracted_data['SBP'] = safe_extract(r'systolic blood pressure[\w\s]*?(\d+\.?\d*)\s?mmHg', summary_text, is_float=True)
    extracted_data['Resp'] = safe_extract(r'respiratory rate[\w\s]*?(\d+)\s?breaths', summary_text, is_float=False)
    extracted_data['Temp'] = safe_extract(r'body temperature[\w\s]*?(\d+\.?\d*)\s?°C', summary_text, is_float=True)
    extracted_data['MAP'] = safe_extract(r'mean arterial pressure[\w\s]*?(\d+\.?\d*)\s?mmHg', summary_text, is_float=True)
    extracted_data['O2Sat'] = safe_extract(r'oxygen saturation[\w\s]*?(\d+)\s?%', summary_text, is_float=False)
    extracted_data['Unit2'] = 0 if 'not Unit 2' in summary_text else 1
    extracted_data['Gender'] = 1 if 'male' in summary_text else 0
    extracted_data['Unit1'] = 1 if 'admitted to Unit 1' in summary_text else 0
    extracted_data['FiO2'] = safe_extract(r'fraction of inspired oxygen[\w\s]*?(\d+\.?\d*)', summary_text, is_float=True)
    extracted_data['EtCO2'] = safe_extract(r'end-tidal CO2[\w\s]*?(\d+\.?\d*)\s?mmHg', summary_text, is_float=True)

    return [extracted_data[key] for key in feature_names]

# Extract features from PDF
def extract_features_from_pdf(pdf_path):
    extracted_data = {name: 0 for name in feature_names}

    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = pdf.pages[0].extract_text()

        extracted_data = extract_features_from_summary(text)
    except Exception as e:
        print(f"Error processing PDF: {e}")

    return extracted_data

# Predict sepsis function
def predict_sepsis(features):
    input_data = pd.DataFrame([features], columns=feature_names)
    input_data = input_data.apply(pd.to_numeric, errors='coerce')

    # Predictions from models
    preds_catboost = catboost.predict_proba(input_data)[:, 1]
    preds_xgb = xgb.predict_proba(input_data)[:, 1]
    preds_rf = rf.predict_proba(input_data)[:, 1]

    preds_blend = np.column_stack((preds_catboost, preds_xgb, preds_rf))

    final_prediction = meta_learner_blend.predict(preds_blend)[0]
    return 'Yes' if final_prediction == 1 else 'No'

# Flask route
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            summary_text = request.form.get('summary_text')
            if summary_text:
                user_features = extract_features_from_summary(summary_text)
                prediction = predict_sepsis(user_features)
            else:
                pdf_file = request.files.get('pdf_file')
                if pdf_file:
                    upload_folder = 'uploads'
                    os.makedirs(upload_folder, exist_ok=True)
                    pdf_path = os.path.join(upload_folder, pdf_file.filename)
                    pdf_file.save(pdf_path)
                    user_features = extract_features_from_pdf(pdf_path)
                    prediction = predict_sepsis(user_features)
                    os.remove(pdf_path)  # Clean up the uploaded PDF
        except Exception as e:
            print(f"Error during prediction: {e}")

    return render_template('fl.html', prediction=prediction)

# Run Flask app
if __name__ == '__main__':
     app.run(port=5001, debug=True)


