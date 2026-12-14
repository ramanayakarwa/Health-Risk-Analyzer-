"""Dataset fields, interface labels, fictional defaults and valid categories."""
NAMES = {"heart": "Heart disease", "diabetes": "Diabetes", "stroke": "Stroke"}
YES = {0: "No", 1: "Yes"}
AGE = ("Age in years", 54, (1, 120))
BMI = ("Body mass index", 26.0, (1.0, 150.0))
FIELDS = {
    "heart": {
        "age": AGE, "sex": ("Sex", 0, {0: "Female", 1: "Male"}),
        "cp": ("Chest pain code", 2, dict(enumerate(["Typical angina", "Atypical angina",
                                                     "Non-anginal pain", "Asymptomatic"]))),
        "trestbps": ("Resting blood pressure", 130, (1, 350)),
        "chol": ("Serum cholesterol", 234, (1, 1500)),
        "fbs": ("Fasting blood sugar above 120 mg/dL", 0, YES),
        "restecg": ("Resting ECG code", 0, {0: "0", 1: "1", 2: "2"}),
        "thalach": ("Maximum heart rate", 155, (1, 300)),
        "exang": ("Exercise-induced angina", 0, YES),
        "oldpeak": ("ST depression", 1.2, (0.0, 20.0)),
        "slope": ("ST slope code", 1, {0: "0", 1: "1", 2: "2"}),
        "ca": ("Major vessel count", 0, {i: str(i) for i in range(4)}),
        "thal": ("Thal code", 0, {0: "0", 1: "1", 2: "2"})},
    "diabetes": {
        "Gender": ("Gender", "F", {"F": "Female", "M": "Male"}), "AGE": AGE,
        "Urea": ("Urea", 5.1, (0.1, 100.0)), "Cr": ("Creatinine", 78.0, (0.1, 2000.0)),
        "HbA1c": ("HbA1c (%)", 6.2, (0.1, 30.0)), "Chol": ("Cholesterol", 4.8, (0.1, 50.0)),
        "TG": ("Triglycerides", 1.4, (0.1, 100.0)), "HDL": ("HDL", 1.3, (0.1, 50.0)),
        "LDL": ("LDL", 2.7, (0.1, 50.0)), "VLDL": ("VLDL", 0.6, (0.1, 100.0)), "BMI": BMI},
    "stroke": {
        "gender": ("Gender", "Female", {s: s for s in ["Female", "Male", "Other"]}),
        "age": ("Age in years", 63.0, (0.01, 120.0)),
        "hypertension": ("Hypertension", 1, YES), "heart_disease": ("Heart disease", 0, YES),
        "ever_married": ("Ever married", "Yes", {"No": "No", "Yes": "Yes"}),
        "work_type": ("Employment", "Private", {"Govt_job": "Government", "Private": "Private",
                     "Self-employed": "Self-employed", "children": "Children", "Never_worked": "Never worked"}),
        "Residence_type": ("Residence", "Urban", {"Urban": "Urban", "Rural": "Rural"}),
        "avg_glucose_level": ("Average glucose level", 140.0, (0.1, 600.0)), "bmi": BMI,
        "smoking_status": ("Smoking history", "Unknown", {s: s.capitalize() for s in
                           ["Unknown", "formerly smoked", "never smoked", "smokes"]})}}
