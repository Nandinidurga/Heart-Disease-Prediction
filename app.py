app.pyfrom flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load model and feature names
model = pickle.load(open("model/model.pkl", "rb"))
feature_names = pickle.load(open("model/feature_names.pkl", "rb"))

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict-page')
def predict_page():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return 'No file uploaded.'
    
    file = request.files['file']
    data = pd.read_csv(file)

    # Drop target column if present
    if 'target' in data.columns:
        data = data.drop(columns=['target'])

    # Drop unnamed columns (from saved CSVs)
    data = data.loc[:, ~data.columns.str.startswith('Unnamed')]

    # Reorder or select required features
    data = data[feature_names]

    # Predict
    predictions = model.predict(data)
    data['Prediction'] = predictions
    counts = data['Prediction'].value_counts().to_dict()

    return render_template(
        'index.html',
        tables=[data.to_html(classes='table table-bordered table-striped', index=False)],
        counts=counts
    )

@app.route('/manual-entry')
def manual_entry():
    return render_template('manual_form.html')

@app.route('/predict-manual', methods=['POST'])
def predict_manual():
    try:
        input_features = [float(request.form.get(f)) for f in feature_names]
        input_df = pd.DataFrame([input_features], columns=feature_names)
        prediction = model.predict(input_df)[0]
        result = "Positive (Heart Disease)" if prediction == 1 else "Negative (No Heart Disease)"
        return render_template('manual_form.html', result=result)
    except Exception as e:
        return f"Error: {e}"

if __name__ == '__main__':
    app.run(debug=True)
