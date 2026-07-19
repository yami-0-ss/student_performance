import os
import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# Load the Gaussian Naive Bayes model safely
MODEL_PATH = "naive_model.pkl"
model = None

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
else:
    print(f"Warning: {MODEL_PATH} not found. Ensure it is placed in the root directory.")

# Elegant Minimalist Nordic Light Palette
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Analytics Inference Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #f4f7f6;
            --card-bg: #ffffff;
            --text-main: #1e293b;
            --text-muted: #64748b;
            --primary: #0f766e;
            --primary-light: #14b8a6;
            --accent-success: #10b981;
            --border: #e2e8f0;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'DM Sans', sans-serif;
        }

        body {
            background-color: var(--bg-color);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 2rem 1rem;
        }

        .wrapper {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 2.5rem;
            width: 100%;
            max-width: 460px;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.04);
        }

        h1 {
            font-size: 1.5rem;
            font-weight: 700;
            color: var(--text-main);
            margin-bottom: 0.25rem;
        }

        .subtitle {
            font-size: 0.9rem;
            color: var(--text-muted);
            margin-bottom: 2rem;
        }

        .input-wrapper {
            margin-bottom: 1.25rem;
        }

        label {
            display: block;
            font-size: 0.85rem;
            font-weight: 500;
            margin-bottom: 0.5rem;
            color: var(--text-main);
        }

        input {
            width: 100%;
            padding: 0.75rem 1rem;
            background: #fafafa;
            border: 1px solid var(--border);
            border-radius: 10px;
            color: var(--text-main);
            font-size: 0.95rem;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        }

        input:focus {
            outline: none;
            background: #ffffff;
            border-color: var(--primary-light);
            box-shadow: 0 0 0 3px rgba(20, 184, 166, 0.15);
        }

        .btn-submit {
            width: 100%;
            padding: 0.85rem;
            background: var(--primary);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 0.95rem;
            font-weight: 500;
            cursor: pointer;
            transition: background 0.2s ease;
            margin-top: 1rem;
        }

        .btn-submit:hover {
            background: #115e59;
        }

        .output-panel {
            margin-top: 1.5rem;
            padding: 1.25rem;
            border-radius: 12px;
            background: #f0fdf4;
            border: 1px solid #bbf7d0;
            text-align: center;
            display: none;
        }

        .output-panel.visible {
            display: block;
            animation: slideUp 0.3s ease-out;
        }

        .output-heading {
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #166534;
            margin-bottom: 0.25rem;
        }

        .output-data {
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--accent-success);
        }

        @keyframes slideUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>

<div class="wrapper">
    <h1>Inference Engine</h1>
    <p class="subtitle">Evaluate real-time statistical predictions</p>

    <form id="predictionForm">
        <div class="input-wrapper">
            <label for="study_time">Study Duration (Hours)</label>
            <input type="number" id="study_time" name="study_time_hours" step="any" placeholder="0.0" required>
        </div>

        <div class="input-wrapper">
            <label for="attendance">Attendance Engagement (%)</label>
            <input type="number" id="attendance" name="attendance_percent" step="any" placeholder="0.0" min="0" max="100" required>
        </div>

        <div class="input-wrapper">
            <label for="sleep">Rest Cycles (Hours)</label>
            <input type="number" id="sleep" name="sleep_hours" step="any" placeholder="0.0" required>
        </div>

        <button type="submit" class="btn-submit">Compute Matrix</button>
    </form>

    <div class="output-panel" id="outputPanel">
        <div class="output-heading">Prediction Matrix Result</div>
        <div class="output-data" id="outputData">-</div>
    </div>
</div>

<script>
    document.getElementById('predictionForm').addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const payload = {
            study_time_hours: parseFloat(document.getElementById('study_time').value),
            attendance_percent: parseFloat(document.getElementById('attendance').value),
            sleep_hours: parseFloat(document.getElementById('sleep').value)
        };

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const metrics = await response.json();
            const panel = document.getElementById('outputPanel');
            const dataNode = document.getElementById('outputData');

            if (metrics.prediction) {
                dataNode.textContent = metrics.prediction;
                panel.classList.add('visible');
            } else {
                dataNode.textContent = "Processing Error";
                panel.classList.add('visible');
            }
        } catch (err) {
            console.error("Transmission failed:", err);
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
        return jsonify({'error': 'Target environment lacks functional model artifact'}), 500
        
    try:
        req_data = request.get_json()
        
        # Mapping properties to arrays matching model expectation
        features = np.array([[
            float(req_data.get('study_time_hours', 0)),
            float(req_data.get('attendance_percent', 0)),
            float(req_data.get('sleep_hours', 0))
        ]])
        
        prediction = model.predict(features)[0]
        return jsonify({'prediction': str(prediction)})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
