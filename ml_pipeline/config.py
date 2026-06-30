import os 

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) 
DATA_PATH = os.path.join(BASE_DIR, "insurance.csv") 
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl") 

TIER_1_CITIES = [
    "Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Pune"
]

TIER_2_CITIES = [
    "Jaipur", "Chandigarh", "Indore", "Lucknow", "Patna", "Ranchi", "Visakhapatnam", "Coimbatore",
    "Bhopal", "Nagpur", "Vadodara", "Surat", "Rajkot", "Jodhpur", "Raipur", "Amritsar", "Varanasi",
    "Agra", "Dehradun", "Mysore", "Jabalpur", "Guwahati", "Thiruvananthapuram", "Ludhiana", "Nashik",
    "Allahabad", "Udaipur", "Aurangabad", "Hubli", "Belgaum", "Salem", "Vijayawada", "Tiruchirappalli",
    "Bhavnagar", "Gwalior", "Dhanbad", "Bareilly", "Aligarh", "Gaya", "Kozhikode", "Warangal",
    "Kolhapur", "Bilaspur", "Jalandhar", "Noida", "Guntur", "Asansol", "Siliguri"
]

CATEGORICAL_FEATURES = ["age_group", "lifestyle_risk", "occupation", "city_tier"]

NUMERIC_FEATURES = ["bmi", "income_lpa"]

TARGET_COLUMN = "insurance_premium_category"