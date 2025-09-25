from flask import Flask, render_template, request, flash, redirect, url_for
import pandas as pd
import pickle
import os

app = Flask(__name__)
app.secret_key = os.urandom(24) # Required for flash messages

# Load model and feature names
with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)
with open("model/feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict-page')
def predict_page():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            flash('No file part in the request.')
            return redirect(url_for('predict_page'))

        file = request.files['file']
        if file.filename == '':
            flash('No file selected. Please choose a CSV file.')
            return redirect(url_for('predict_page'))

        if file and file.filename.endswith('.csv'):
            data = pd.read_csv(file)

            # Drop target column if present
            if 'target' in data.columns:
                data = data.drop(columns=['target'])

            # Reorder or select required features
            data_for_prediction = data[feature_names]

            # Predict
            predictions = model.predict(data_for_prediction)
            data['Prediction'] = ["Positive" if p == 1 else "Negative" for p in predictions]
            counts = data['Prediction'].value_counts().to_dict()

            return render_template(
                'index.html',
                tables=[data.to_html(classes='table table-bordered table-striped', index=False)],
                counts=counts
            )
        else:
            flash('Please upload a valid CSV file.')
            return redirect(url_for('predict_page'))
    except Exception as e:
        flash(f"An error occurred: {e}. Please check your CSV file format and columns.")
        return redirect(url_for('predict_page'))

@app.route('/manual-entry')
def manual_entry():
    return render_template('manual_form.html', features=feature_names)

@app.route('/predict-manual', methods=['POST'])
def predict_manual():
    try:
        input_features = [float(request.form.get(f)) for f in feature_names]
        input_df = pd.DataFrame([input_features], columns=feature_names)
        prediction = model.predict(input_df)[0]
        result = "Positive (Heart Disease)" if prediction == 1 else "Negative (No Heart Disease)"
        return render_template('manual_form.html', result=result, features=feature_names)
    except (ValueError, TypeError):
        flash("Invalid input. Please ensure all fields are filled with numbers.")
        return redirect(url_for('manual_entry'))

if __name__ == '__main__':
    app.run(debug=True)
