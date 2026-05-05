from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel
import os

app = FastAPI()

# Intentamos cargar el modelo
try:
    model = joblib.load("model.pkl")
    print("✅ Modelo cargado correctamente")
except Exception as e:
    model = None

class Cliente(BaseModel):
    age: int; job: int; marital: int; education: int; default: int
    housing: int; loan: int; contact: int; month: int; day_of_week: int
    campaign: int; pdays: int; previous: int; poutcome: int
    emp_var_rate: float
    cons_price_idx: float
    cons_conf_idx: float
    euribor3m: float
    nr_employed: float

@app.get("/")
def home():
    return {"status": "API Funcionando"}

@app.post("/predict")
def predict(c: Cliente):
    try:
        datos = c.dict()
        
        # El orden EXACTO que pide el modelo según tu train.py
        columnas_ordenadas = [
            "age", "job", "marital", "education", "default", "housing", "loan",
            "contact", "month", "day_of_week", "campaign", "pdays", "previous",
            "poutcome", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
            "euribor3m", "nr.employed"
        ]
        
        # Creamos el diccionario con los nombres correctos y el orden exacto
        datos_finales = {
            "age": datos["age"], "job": datos["job"], "marital": datos["marital"],
            "education": datos["education"], "default": datos["default"],
            "housing": datos["housing"], "loan": datos["loan"],
            "contact": datos["contact"], "month": datos["month"],
            "day_of_week": datos["day_of_week"], "campaign": datos["campaign"],
            "pdays": datos["pdays"], "previous": datos["previous"],
            "poutcome": datos["poutcome"], 
            "emp.var.rate": datos["emp_var_rate"],
            "cons.price.idx": datos["cons_price_idx"],
            "cons.conf.idx": datos["cons_conf_idx"],
            "euribor3m": datos["euribor3m"], 
            "nr.employed": datos["nr_employed"]
        }
        
        # Creamos el DataFrame asegurando el orden de las columnas
        df = pd.DataFrame([datos_finales])[columnas_ordenadas]
        
        pred = model.predict(df)[0]
        return {"resultado": "Suscrito (YES)" if pred == 1 else "No suscrito (NO)"}
    
    except Exception as e:
        return {"error": f"Error en la predicción: {str(e)}"}
       