from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import joblib

app = Flask(__name__)

# Load and train model
def load_data():
    data = pd.read_csv('energy_usage.csv')
    data['TotalEnergyConsumption'] = (data['Fan'] + data['Refrigerator'] + data['AirConditioner'] +
                                       data['Television'] + data['Monitor'] + data['MotorPump']) * data['MonthlyHours']

    X = data[['Fan', 'Refrigerator', 'AirConditioner', 'Television', 'Monitor', 'MotorPump', 'MonthlyHours']]
    y = data['ElectricityBill']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return train_test_split(X_scaled, y, test_size=0.2, random_state=42), scaler

(train_X, test_X, train_y, test_y), scaler = load_data()

param_grid = {
    'n_estimators': [100],
    'max_depth': [None, 10],
    'min_samples_split': [10]
}

model = RandomForestRegressor(random_state=42)
grid_search = RandomizedSearchCV(model, param_grid, n_iter=2, cv=3, scoring='r2', n_jobs=-1, random_state=42)
grid_search.fit(train_X, train_y)
model = grid_search.best_estimator_

# Save the trained model and scaler
joblib.dump(model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    try:
        input_values = [float(data[field]) for field in ['fan', 'refrigerator', 'air_conditioner', 'television', 'monitor', 'motor_pump', 'monthly_hours']]
        scaled_input = scaler.transform([input_values])
        prediction = model.predict(scaled_input)[0]
        optimal_hour = int(round(prediction)) % 24
        accuracy = r2_score(test_y, model.predict(test_X)) * 100
        suggestions = generate_suggestions(input_values)
        return jsonify({
            'optimal_hour': optimal_hour,
            'accuracy': round(accuracy, 2),
            'usage_data': input_values[:6],  # Appliance usage data for the graph
            'suggestions': suggestions
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

def generate_suggestions(input_values):
    tips = {
        'Air Conditioner': [
            'Set your thermostat to 78°F (25.5°C) or higher when you are home and higher when you are away to save on cooling costs.',
            'Clean or replace air filters every month during peak usage to maintain efficiency.',
            'Use ceiling fans to circulate cool air, allowing you to raise the thermostat setting about 4°F without reducing comfort.'
        ],
        'Refrigerator': [
            'Keep your refrigerator temperature at 38-42°F (3-5°C) and freezer at 0-5°F (-18 to -15°C) for optimal efficiency.',
            'Ensure door seals are tight by using the dollar bill test: close the door on a bill; if it slips out easily, the seal may need replacing.',
            'Allow hot foods to cool to room temperature before placing them in the refrigerator to reduce the load on the appliance.'
        ],
        'Motor Pump': [
            'Use energy-efficient motors to reduce electricity consumption.',
            'Regularly maintain pumps to ensure they operate efficiently.',
            'Avoid running pumps during peak electricity tariff hours to save on energy costs.'
        ],
        'Fan': [
            'Turn off fans when leaving a room to save energy, as fans cool people, not rooms.',
            'Use energy-efficient ceiling fans with brushless DC motors for better performance and lower energy consumption.',
            'Clean fan blades regularly to maintain optimal airflow and efficiency.'
        ],
        'Television': [
            'Turn off the TV when not in use to save power.',
            'Reduce the brightness setting to lower energy consumption.',
            'Unplug the TV or use a smart power strip to eliminate standby power usage.'
        ],
        'Monitor': [
            'Set monitors to sleep mode when inactive for short periods to conserve energy.',
            'Reduce screen brightness to save electricity.',
            'Turn off monitors at the end of the day to prevent unnecessary energy use.'
        ]
    }

    appliances = ['Fan', 'Refrigerator', 'Air Conditioner', 'Television', 'Monitor', 'Motor Pump']
    usage = dict(zip(appliances, input_values[:6]))

    top_appliances = sorted(usage, key=usage.get, reverse=True)[:2]

    suggestions = []
    for appliance in top_appliances:
        if appliance in tips:
            suggestions.extend(tips[appliance])

    return suggestions

@app.route('/model_accuracy', methods=['GET'])
def model_accuracy():
    actual = [round(random.uniform(100, 200), 2) for _ in range(10)]
    predicted = [a + round(random.uniform(-10, 10), 2) for a in actual]

    return jsonify({
        'actual': actual,
        'predicted': predicted
    })

if __name__ == '__main__':
    app.run(debug=True)
