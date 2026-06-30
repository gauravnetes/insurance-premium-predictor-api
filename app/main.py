from fastapi import FastAPI 
from fastapi.responses import JSONResponse 
from pydantic import BaseModel, Field, computed_field
from typing import Literal, Annotated
import pickle 
import pandas as pd 

from ml_pipeline.config import TIER_1_CITIES, TIER_2_CITIES 

with open('models/model.pkl', 'rb') as f: 
    model = pickle.load(f) 
    
app = FastAPI() 

# pydantic model to validate incoming data 
class UserInput(BaseModel): 
    age: Annotated[int, Field(..., gt=0, le=120, description="Age of the Person")]
    weight: Annotated[float, Field(..., gt=0, description="Weight of the Person")]
    height: Annotated[float, Field(..., gt=0, description="Height of the Person")]
    income_lpa: Annotated[float, Field(..., gt=0, description="Annual Salaryy of the Person in LPA")] 
    smoker: Annotated[bool, Field(..., description="Is the Person a smoker")]
    city: Annotated[str, Field(..., description="Person's city")]
    occupation: Annotated[Literal['retired', 'freelancer', 'student', 'government_job','business_owner', 'unemployed', 'private_job'], Field(..., description='Occupation of the Person')]
    
    @computed_field
    @property
    def bmi(self) -> float: 
        return self.weight / (self.height**2) 
    
    @computed_field
    @property
    def lifestyle_risk(self) -> str: 
        if self.smoker and self.bmi > 30: 
            return "high" 
        elif self.smoker or self.bmi > 27: 
            return "medium"
        else: 
            return "low" 
        
    @computed_field
    @property
    def age_group(self) -> str: 
        if self.age < 25: 
            return "young" 
        elif self.age < 45: 
            return "adult" 
        elif self.age < 60: 
            return "middle_age" 
        return "senior" 
    
    @computed_field
    @property
    def city_tier(self) -> int: 
        if self.city in TIER_1_CITIES: 
            return 1
        elif self.city in TIER_2_CITIES: 
            return 2 
        else: 
            return 3 
        
        
@app.post('/predict') 
def predict_premium(data: UserInput): 
    input_df = pd.DataFrame([{
        'bmi': data.bmi, 
        'age_group': data.age_group, 
        'lifestyle_risk': data.lifestyle_risk, 
        'city_tier': data.city_tier, 
        'income_lpa': data.income_lpa, 
        'occupation': data.occupation 
    }])
    
    prediction = model.predict(input_df)[0]
    
    return JSONResponse(status_code=200, content={'predicted_category': prediction}) 

