from flask import Flask, request, redirect, url_for, render_template, jsonify, send_file, session
import pickle
import numpy as np
import pandas as pd
import io
import re
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.units import inch
import matplotlib.pyplot as plt
import base64
from io import BytesIO
import mysql.connector
from mysql.connector import Error
from werkzeug.security import generate_password_hash, check_password_hash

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

# Database connection setup
def get_db_connection():
    try:
        connection = mysql.connector.connect(
            host='localhost',
            database='mydatabase',
            user='root',
            password='Sindhuja@2002'
        )
        return connection
    except Error as e:
        print(f"Error connecting to MySQL: {e}")
        return None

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
    return render_template('Login.html')

@app.route('/home')
def home():
    return render_template('signin.html')

@app.route('/login', methods=['POST'])
def login():
    username = request.form['username']
    password = request.form['password']

    connection = get_db_connection()
    if connection:
        cursor = connection.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
        user = cursor.fetchone()
        cursor.close()
        connection.close()

        if user and check_password_hash(user['password'], password):
            return redirect(url_for('new'))
        else:
            return "Invalid username or password. Please try again."
    else:
        return "Database connection error."

@app.route('/signuppage', methods=['GET', 'POST'])
def signuppage():
    return render_template("signup.html")

@app.route('/signup', methods=['POST'])
def signup():
    msg = ''
    if 'username' in request.form and 'password' in request.form and 'email' in request.form:
        username = request.form['username']
        password = request.form['password']
        email = request.form['email']

        # Perform validation
        if not re.match(r'[^@]+@[^@]+\.[^@]+', email):
            msg = 'Invalid email address!'
        elif not re.match(r'[A-Za-z0-9]+', username):
            msg = 'Username must contain only characters and numbers!'
        elif not username or not password or not email:
            msg = 'Please fill out the form!'
        else:
            hashed_password = generate_password_hash(password, method='sha256')
            connection = get_db_connection()
            if connection:
                cursor = connection.cursor()
                try:
                    cursor.execute(
                        "INSERT INTO users (username, password, email) VALUES (%s, %s, %s)",
                        (username, hashed_password, email)
                    )
                    connection.commit()
                    msg = 'You have successfully registered!'
                except Error as e:
                    msg = f"An error occurred: {e}"
                finally:
                    cursor.close()
                    connection.close()
            else:
                msg = 'Database connection error.'
    else:
        msg = 'Please fill out the form!'
    return render_template('Login.html', msg=msg)

@app.route('/signin', methods=['POST'])
def signin():
    msg = ''
    if 'username' in request.form and 'password' in request.form:
        username = request.form['username']
        password = request.form['password']

        connection = get_db_connection()
        if connection:
            cursor = connection.cursor(dictionary=True)
            cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
            user = cursor.fetchone()
            cursor.close()
            connection.close()

            if user and check_password_hash(user['password'], password):
                session['loggedin'] = True
                session['username'] = username
                msg = 'Logged in successfully!'
                return render_template("New.html")
            else:
                msg = 'Incorrect username/password!'
        else:
            msg = 'Database connection error.'
    return render_template('signup.html', msg=msg)

@app.route('/profile')
def profile():
    if 'loggedin' in session:
        return f"Hello, {session['username']}! Welcome to your profile."
    return redirect(url_for('new'))

@app.route('/new')
def new():
    return render_template('new.html')

@app.route('/web1')
def web1():
    return render_template('web1.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [
            float(request.form.get('a', 0)), float(request.form.get('b', 0)), float(request.form.get('c', 0)), float(request.form.get('d', 0)),
            float(request.form.get('e', 0)), float(request.form.get('f', 0)), float(request.form.get('g', 0)), float(request.form.get('h', 0)),
            float(request.form.get('i', 0)), float(request.form.get('j', 0)), float(request.form.get('k', 0)), float(request.form.get('l', 0)),
            float(request.form.get('m', 0)), float(request.form.get('o', 0)), float(request.form.get('p', 0)), float(request.form.get('q', 0)),
            float(request.form.get('r', 0))
        ]

        prediction, probability = predict_sepsis(features)
        prediction_label = 'Yes' if prediction == 1 else 'No'

        return render_template('after.html', prediction=prediction_label, probability=probability)

    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/generate_pdf', methods=['POST'])
def generate_pdf():
    try:
        features = {
            'HospAdmTime': float(request.form.get('a', 0)),
            'Age': float(request.form.get('b', 0)),
            'ICULOS': float(request.form.get('c', 0)),
            'Hour': float(request.form.get('d', 0)),
            'HR': float(request.form.get('e', 0)),
            'PatientID': float(request.form.get('f', 0)),
            'DBP': float(request.form.get('g', 0)),
            'SBP': float(request.form.get('h', 0)),
            'Resp': float(request.form.get('i', 0)),
            'Temp': float(request.form.get('j', 0)),
            'MAP': float(request.form.get('k', 0)),
            'Unit2': float(request.form.get('l', 0)),
            'O2Sat': float(request.form.get('m', 0)),
            'Gender': float(request.form.get('o', 0)),
            'Unit 1': float(request.form.get('p', 0)),
            'FiO2': float(request.form.get('q', 0)),
            'EtCO2': float(request.form.get('r', 0)),
        }

        normal_ranges = {
            'HR': (60, 100),
            'DBP': (60, 80),
            'SBP': (90, 120),
            'Resp': (12, 16),
            'Temp': (36.5, 37.5),
            'O2Sat': (95, 100),
            'FiO2': (0.21, 0.5),
            'EtCO2': (35, 45),
            'MAP': (70, 100)
        }

        prediction, probability = predict_sepsis(list(features.values()))
        prediction_label = 'Yes' if prediction == 1 else 'No'
        
        if probability >= 0.7:
            condition_severity = 'Serious'
        elif 0.4 <= probability < 0.7:
            condition_severity = 'Mild'
        else:
            condition_severity = 'No Sepsis'

        buffer = io.BytesIO()
        pdf = SimpleDocTemplate(buffer, pagesize=letter)
        elements = []

        styles = getSampleStyleSheet()
        title_style = styles['Title']
        title_style.spaceBefore = 0
        title = Paragraph("MEDICAL REPORT", title_style)
        elements.append(title)

        sepsis_info = Paragraph(f"<b>Sepsis Diagnosis:</b> {prediction_label} ({condition_severity} Condition)", styles['Title'])
        elements.append(sepsis_info)
        elements.append(Spacer(1, 12))

        table_data = [['Parameter', 'Value', 'Normal Range', 'Condition']]
        high_values = []
        low_values = []

        for key, value in features.items():
            if key in normal_ranges:
                low, high = normal_ranges[key]
                condition = 'Normal'
                if float(value) < low:
                    condition = 'Low'
                    low_values.append(key)
                elif float(value) > high:
                    condition = 'High'
                    high_values.append(key)
                table_data.append([key, value, f"{low}-{high}", condition])
            else:
                table_data.append([key, value, 'N/A', 'N/A'])

        table_data.append(['Sepsis Prediction', prediction_label, 'N/A', 'N/A'])
        table_data.append(['Sepsis Probability', f"{probability:.2f}", 'N/A', 'N/A'])

        table = Table(table_data, colWidths=[2 * inch] * 4)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.gray),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ]))
        elements.append(table)
        elements.append(Spacer(1, 12))

        feedback = []

        if any(param in high_values + low_values for param in ['HR', 'SBP', 'DBP', 'MAP', 'Temp']):
            reason = ', '.join([f"high {param}" if param in high_values else f"low {param}" for param in ['HR', 'SBP', 'DBP', 'MAP', 'Temp'] if param in high_values + low_values])
            feedback.append(f"1. You might get heart diseases, go for a heart checkup.")
            feedback.append(f"   Reason: Due to {reason}.")
            feedback.append(f"   Remedy: Do exercise. Take healthy foods, reduce cholesterol and fatty foods.")

        if any(param in high_values + low_values for param in ['Resp', 'O2Sat', 'FiO2', 'EtCO2']):
            reason = ', '.join([f"high {param}" if param in high_values else f"low {param}" for param in ['Resp', 'O2Sat', 'FiO2', 'EtCO2'] if param in high_values + low_values])
            feedback.append(f"2. You might get lung diseases like pneumonia.")
            feedback.append(f"   Reason: Due to {reason}.")
            feedback.append(f"   Remedy: Do Yoga, Go for a walk, avoid pollution.")

        if any(param in high_values + low_values for param in ['MAP', 'SBP', 'DBP']):
            reason = ', '.join([f"high {param}" if param in high_values else f"low {param}" for param in ['MAP', 'SBP', 'DBP'] if param in high_values + low_values])
            feedback.append(f"3. You might get kidney dysfunction.")
            feedback.append(f"   Reason: Due to {reason}.")
            feedback.append(f"   Remedy: Drink more water, try avoiding direct sun rays, avoid junk foods.")

        if feedback:
            feedback_title = Paragraph("<b>FEEDBACKS:</b>", styles['Heading2'])
            elements.append(feedback_title)
            elements.append(Spacer(1, 12))
            for item in feedback:
                elements.append(Paragraph(item, styles['Normal']))
                elements.append(Spacer(1, 6))

        pdf.build(elements)
        buffer.seek(0)
        return send_file(buffer, as_attachment=True, download_name='medical_report.pdf', mimetype='application/pdf')

    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/generate_chart', methods=['POST'])
def generate_chart():
    try:
        features = {
            'HR': float(request.form.get('e', 0)),
            'DBP': float(request.form.get('g', 0)),
            'SBP': float(request.form.get('h', 0)),
            'Resp': float(request.form.get('i', 0)),
            'Temp': float(request.form.get('j', 0)),
            'O2Sat': float(request.form.get('m', 0)),
            'FiO2': float(request.form.get('q', 0)),
            'EtCO2': float(request.form.get('r', 0)),
            'MAP': float(request.form.get('k', 0))
        }

        normal_ranges = {
            'HR': (60, 100),
            'DBP': (60, 80),
            'SBP': (90, 120),
            'Resp': (12, 16),
            'Temp': (36.5, 37.5),
            'O2Sat': (95, 100),
            'FiO2': (0.21, 0.5),
            'EtCO2': (35, 45),
            'MAP': (70, 100)
        }

        colors = []
        for key, value in features.items():
            if key in normal_ranges:
                low, high = normal_ranges[key]
                if value < low:
                    colors.append('yellow')
                elif value > high:
                    colors.append('red')
                else:
                    colors.append('green')

        plt.figure(figsize=(8, 4))
        plt.bar(features.keys(), features.values(), color=colors)
        plt.xlabel('Parameters')
        plt.ylabel('Values')
        plt.title('Patient Input Values')

        img = BytesIO()
        plt.savefig(img, format='png')
        img.seek(0)
        plt.close()

        img_base64 = base64.b64encode(img.getvalue()).decode('utf-8')
        return jsonify({'chart': f"data:image/png;base64,{img_base64}"})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)

