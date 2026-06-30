import pickle 
import pandas as pd  
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import OneHotEncoder 
from sklearn.pipeline import Pipeline 
from sklearn.compose import ColumnTransformer 
from sklearn.metrics import accuracy_score, classification_report 

from ml_pipeline.config import DATA_PATH, MODEL_PATH, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN

from ml_pipeline.preprocessing import preprocess_data


def build_pipeline() -> Pipeline: 
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES), 
            ("num", "passthrough", NUMERIC_FEATURES) 
        ]
    )
    
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor), 
        ("classifier", RandomForestClassifier(random_state=42)) 
    ])
    
    return pipeline 

def main(): 
    print("1. Loading Data... ") 
    df = pd.read_csv(DATA_PATH) 
    
    
    print("2. Preprocessing data...") 
    df_processed = preprocess_data(df) 
    
    X = df_processed[CATEGORICAL_FEATURES + NUMERIC_FEATURES] 
    y = df_processed[TARGET_COLUMN] 
    
    print("3. Splitting Data...") 
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1) 
    
    print("4. Training Model...") 
    pipeline = build_pipeline() 
    pipeline.fit(X_train, y_train) 
    
    print("5. Evaluating model...") 
    y_pred = pipeline.predict(X_test) 
    acc = accuracy_score(y_test, y_pred)  
    
    print(f"\nAccuracy: {acc:.4f}") 
    print("Classification Report: ") 
    
    print(f"\n6. Saving model to {MODEL_PATH}...") 
    with open(MODEL_PATH, "wb") as f: 
        pickle.dump(pipeline, f) 
        
    print("Execution Completed!!") 
    
if __name__ == "__main__": 
    main() 