from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib



app = Flask(__name__)

# Load saved model
regressor = joblib.load('model.sav')

# Load datasets
dataset = pd.read_csv('Final_Dataset.csv')
dataset2 = pd.read_csv('Trainset.csv')

dataset2.drop('ElectricalConductivity(ds/m)', axis=1, inplace=True)

# Features and target
X = dataset.loc[:, dataset.columns != 'Production']
X = X.drop('Unnamed: 0', axis=1).copy()
y = dataset['Production']

l = list(X.columns)

def predict(season, crop, area, rainfall, temperature, pH, nitrogen):
    first = np.zeros((1, len(l)))
    first[0][l.index('pH')] = pH
    first[0][l.index('Nitrogen(kg/ha)')] = nitrogen
    first[0][l.index('Area')] = area
    first[0][l.index('Rainfall')] = rainfall
    first[0][l.index('Temperature')] = temperature

    if season in l:
        first[0][l.index(season)] = 1

    if crop in l:
        first[0][l.index(crop)] = 1

    gt = regressor.predict(first)

    z_pred = int(gt[0])

    return z_pred


def generateGraph(season, crop, area, rainfall, temperature, pH, nitrogen):



    df = dataset2.loc[dataset2['Season'] == season]
    crops = df['Crop'].unique()

    O = []
    P = []

    for c in crops:

        if (c != 'Sugarcane' and c != crop and c != 'Potato') or season == 'Whole Year':

            O.append(c)
            P.append(predict(season, c, area, rainfall, temperature, pH, nitrogen))

    return O, P


@app.route('/')
def home():
    return render_template('home.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/predict', methods=['POST'])
def result():

    if request.method == 'POST':

        fields = ('area', 'rainfall', 'temperature', 'pH', 'nitrogen')
        try:
            values = [float(request.form[key]) for key in fields]
        except ValueError:
            return 'Enter numeric inputs.', 400
        if not np.isfinite(values).all() or values[0] <= 0:
            return 'Enter finite numbers and a positive area.', 400
        season = request.form['season']
        crop = request.form['crop']
        if season not in dataset2['Season'].values or crop not in dataset2['Crop'].values:
            return 'Unknown season or crop.', 400

        area = float(request.form['area']) / dataset2['Area'].max()
        rainfall = float(request.form['rainfall']) / dataset2['Rainfall'].max()
        temperature = float(request.form['temperature']) / dataset2['Temperature'].max()
        pH = float(request.form['pH']) / dataset2['pH'].max()
        nitrogen = float(request.form['nitrogen']) / dataset2['Nitrogen(kg/ha)'].max()

        z_pred = predict(season, crop, area, rainfall, temperature, pH, nitrogen)

        z_pred = z_pred / float(request.form['area'])

        O, P = generateGraph(season, crop, area, rainfall, temperature, pH, nitrogen)

        ranked = sorted(zip(P, O))
        m1 = [score for score, _ in ranked]
        m2 = [label for _, label in ranked]

        if len(m1) >= 3:
            m1 = m1[-3:]
            m2 = m2[-3:]

        return render_template(
            'result.html',
            prediction=str(z_pred),
            crop=O,
            pred=P,
            m1=m1,
            m2=m2,
            c=crop
        )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)
