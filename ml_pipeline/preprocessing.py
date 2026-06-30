import pandas as pd 
from ml_pipeline.config import TIER_1_CITIES, TIER_2_CITIES 

def categorize_age(age): 
    if age < 25: 
        return "young" 
    elif age < 45: 
        return "adult" 
    elif age < 60: 
        return "middle_age" 
    return "senior" 

def categorize_lifestyle_risk(row): 
    if row["smoker"] and row["bmi"] > 30: 
        return "high" 
    elif row["smoker"] or row["bmi"] > 27: 
        return "medium"
    else: 
        return "low" 
    
def categorize_city_tier(city): 
    if city in TIER_1_CITIES: 
        return 1
    elif city in TIER_2_CITIES: 
        return 2 
    else: 
        return 3 
    
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame: 
    # applying feature engg and dropping unused columns 
    df_feat = df.copy() 
    
    df_feat["bmi"] = df_feat["weight"] / (df_feat["height"] ** 2) 
    
    df_feat["age_group"] = df_feat["age"].apply(categorize_age) 
    
    df_feat["lifestyle_risk"] = df_feat.apply(categorize_lifestyle_risk, axis=1) 
    
    df_feat["city_tier"] = df_feat["city"].apply(categorize_city_tier) 
    
    cols_drop = ['age', 'weight', 'height', 'smoker', 'city'] 
    df_feat = df_feat.drop(columns=cols_drop) 
    
    return df_feat 