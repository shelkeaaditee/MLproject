import json
from fastapi import FastAPI
import pickle
from pydantic import BaseModel

app=FastAPI()

class model_input(BaseModel):
    pregnancies : int
    Glucose : int
    BloodPressure : int
    SkinThickness : int
    Insulin : int
    BMI : float
    DiabetesPedigreeFunction : float
    Age : int 

# loading the save model
diabetics_model=pickle.load(open('diabetes_model.sav','rb'))

@app.post('/diabetes_pred')
def diabetes_pred(input_parameters:model_input):
    input_data=input_parameters.json()
    input_dictionary=json.loads(input_data)

    preg = input_dictionary['pregnancies']
    glu = input_dictionary['Glucose']
    bp = input_dictionary['BloodPressure']
    skin = input_dictionary['SkinThickness']
    insulin = input_dictionary['Insulin']
    bmi = input_dictionary['BMI']
    dpf = input_dictionary['DiabetesPedigreeFunction']
    age = input_dictionary['Age']
    
    
    input_list = [preg, glu, bp, skin, insulin, bmi, dpf, age]

    #load model

    prediction=diabetics_model.predict([input_list])

    if(prediction[0]==0):
        return 'the person is not dibetes'
    else:
        return 'person is dibets'
