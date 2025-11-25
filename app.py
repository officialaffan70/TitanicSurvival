from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
# Ensure 'titanic_survival_model.pkl' is in the same folder as this script
model = pickle.load(open('titanic_survival_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    '''
    For rendering results on HTML GUI
    '''
    try:
        # 1. Extract data from form
        pclass = int(request.form['Pclass'])
        sex = request.form['Sex']
        age = float(request.form['Age'])
        sibsp = int(request.form['SibSp'])
        parch = int(request.form['Parch'])

        # 2. Preprocess the data to match model training
        # Our model expects 'Sex_male' (1 for male, 0 for female)
        sex_male = 1 if sex == 'male' else 0

        # 3. Create the feature array
        # Order must match training: [Pclass, Age, SibSp, Parch, Sex_male]
        features = np.array([[pclass, age, sibsp, parch, sex_male]])

        # 4. Make Prediction
        prediction = model.predict(features)
        
        # 5. Interpret result
        if prediction[0] == 1:
            result_text = "Survived 🟢"
            result_class = "success"
        else:
            result_text = "Did Not Survive 🔴"
            result_class = "danger"

        return render_template('index.html', 
                               prediction_text=f'Prediction: Passenger {result_text}', 
                               result_class=result_class)

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(debug=True)