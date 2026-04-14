
from flask import Flask, request, redirect, url_for, render_template, jsonify, send_file, session
import pickle
import numpy as np
import pandas as pd
import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.units import inch
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import base64
from io import BytesIO
import re

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Load models from pickle file
model_file_path = 'blending_classifier_models.pkl'
with open(model_file_path, 'rb') as f:
    loaded_models = pickle.load(f)

catboost = loaded_models['catboost']
xgb_model = loaded_models['xgb']
rf = loaded_models['rf']
meta_learner_blend = loaded_models['meta_learner_blend']

# Feature names corresponding to the model input
feature_names = [
    'HospAdmTime', 'Age', 'ICULOS', 'Hour', 'HR', 'PatientID', 'DBP', 'SBP',
    'Resp', 'Temp', 'MAP', 'Unit2', 'O2Sat', 'Gender',
    'Unit1', 'FiO2', 'EtCO2'
]

users = {}  # In-memory storage for users (you can replace this with a database)

def predict_sepsis(features):
    # Convert input features to DataFrame for model prediction
    input_data = pd.DataFrame([features], columns=feature_names)
    # Predict probabilities with each model
    preds_catboost = catboost.predict_proba(input_data)[:, 1]
    preds_xgb = xgb_model.predict_proba(input_data)[:, 1]
    preds_rf = rf.predict_proba(input_data)[:, 1]
    # Stack predictions and use the meta-learner to make final prediction
    preds_blend = np.column_stack((preds_catboost, preds_xgb, preds_rf))
    final_prediction = meta_learner_blend.predict(preds_blend)[0]
    final_probability = meta_learner_blend.predict_proba(preds_blend)[0, 1]
    return final_prediction, final_probability

@app.route('/')
def index():
    return render_template('signin.html')  # Updated to signin.html

@app.route('/home')
def home():
    if 'username' in session:
        username = session['username']
        return f'Hello, {username}! Welcome to the Home Page!'
    else:
        return redirect(url_for('signin'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    message = ''
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        if not re.match(r'^[a-zA-Z0-9]+$', username):
            message = 'Username must contain only characters and numbers.'
        elif password != confirm_password:
            message = 'Passwords do not match.'
        elif username in users:
            message = 'Username already exists.'
        else:
            users[username] = {'username': username, 'password': password}
            session['username'] = username
            return redirect(url_for('signin'))

    return render_template('signup.html', message=message)

@app.route('/signin', methods=['GET', 'POST'])
def signin():
    message = ''
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = users.get(username)

        if user and user['password'] == password:
            session['username'] = username
            return redirect(url_for('home'))
        else:
            message = 'Invalid username or password.'

    return render_template('signin.html', message=message)

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('index'))

@app.route('/profile')
def profile():
    if 'username' in session:
        username = session['username']
        return f"Hello, {username}! Welcome to your profile."
    else:
        return redirect(url_for('signin'))

if __name__ == '__main__':
    app.run(debug=True)
