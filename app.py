import os
import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# Load the Naive Bayes model safely
MODEL_PATH = "naive_model.pkl"
model = None

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
else:
    print(f"Warning: {MODEL_PATH} not found. Please ensure it's in the root directory.")

# Attractive HTML UI Template with a deep slate and vibrant teal palette
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Performance Prediction Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-gradient: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
            --card-bg: rgba(30, 41, 59, 0.7);
            --accent-color: #0d9488;
            --accent-hover: #0f766e;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --border-color: rgba(255, 255, 255, 0.08);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Inter', sans-serif;
        }

        body {
            background: var(--bg-gradient);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 2rem 1rem;
        }

        .container {
            background: var(--card-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--border-color);
            border-radius: 24px;
            padding: 3rem;
            width: 100%;
            max-width: 540px;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.4);
        }

        header {
            text-align: center;
            margin-bottom: 2.5rem;
        }

        header h1 {
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            margin-bottom: 0.5rem;
            background: linear-gradient(to right, #2dd4bf, #38bdf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        header p {
            color: var(--text-secondary);
            font-size: 0.95rem;
        }

        .form-group {
            margin-bottom: 1.5rem;
        }

        label {
            display: block;
            font-size: 0.875rem;
            font-weight: 500;
            margin-bottom: 0.5rem;
            color: #cbd5e1;
        }

        input[type="number"] {
            width: 100%;
            padding: 0.85rem 1rem;
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            color: var(--text-primary);
            font-size: 1rem;
            transition: all 0.3s ease;
        }

        input[type="number"]:focus {
            outline: none;
            border-color: var(--accent-color);
            box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.2);
        }

        .btn {
            display: block;
            width: 100%;
            padding: 1rem;
            background: var(--accent-color);
            color: white;
            border: none;
            border-radius: 12px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.2s ease, transform 0.1s ease;
            margin-top: 2rem;
        }

        .btn:hover {
            background: var(--accent-hover);
        }

        .btn:active {
            transform: scale(0.98);
        }

        .result-box {
            margin-top: 2.5rem;
            padding: 1.5rem;
            border-radius: 16px;
            background: rgba(13, 148, 136, 0.1);
            border: 1px dashed rgba(13, 148, 136, 0.3);
            text-align: center;
            display: none;
        }

        .result-box.show {
            display: block;
            animation: fadeIn 0.4s ease-out;
        }

        .result-title {
            font-size: 0.875rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-secondary);
            margin-bottom: 0.5rem;
        }

        .result-value {
            font-size: 2.25rem;
            font-weight: 700;
            color: #2dd4bf;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>

<div class="container">
    <header>
        <h1>Predictive Analytics</h1>
        <p>Enter the student data below to evaluate target outcomes</p>
    </header>

    <form id="predictionForm">
        <div class="form-group">
            <label for="study_time">Study Time (Hours)</label>
            <input type="number" id="study_time" name="study_time_hours" step="0.1" placeholder="e.g. 4.5" required min="0">
        </div>
        
        <div class="form-group">
            <label for="attendance">Attendance Percent (%)</label>
            <input type="number" id="attendance" name="attendance_percent" step="0.1" placeholder="e.g. 85.0" required min="0" max="100">
        </div>

        <div class="form-group">
            <label for="sleep_hours">Sleep Hours</label>
            <input type="number" id="sleep_hours" name="sleep_hours" step="0.1" placeholder="e.g. 7.0" required min="0">
        </div>

        <button type="submit" class="btn">Generate Prediction</button>
    </form>

    <div class="result-box" id="resultBox">
        <div class="result-title">Predicted Classification</div>
        <div class="result-value" id="resultValue">-</div>
    </div>
</div>

<script>
    document.getElementById('predictionForm').addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const formData = new FormData(e.target);
        const data = {
            study_time_hours: parseFloat(formData.get('study_time_hours')),
            attendance_percent: parseFloat(formData.get('attendance_percent')),
            sleep_hours: parseFloat(formData.get('sleep_hours'))
        };

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(data)
            });
            
            const result = await response.json();
            const resultBox = document.getElementById('resultBox');
            const resultValue = document.getElementById('resultValue');
            
            if (result.prediction) {
                resultValue.textContent = result.prediction;
                resultBox.classList.add('show');
            } else {
                resultValue.textContent = "Error";
                resultBox.classList.add('show');
            }
        } catch (error) {
            console.error('Error fetching prediction:', error);
        }
    });
</script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model file missing on server'}), 500
        
    try:
        data = request.get_json()
        
        # Extract features exactly as defined in your model metadata
        study_time = data.get('study_time_hours')
        attendance = data.get('attendance_percent')
        sleep_hours = data.get('sleep_hours')
        
        # Format features for model prediction
        features = np.array([[study_time, attendance, sleep_hours]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        return jsonify({'prediction': str(prediction)})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # Bind to PORT provided by Render
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
