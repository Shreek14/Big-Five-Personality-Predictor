import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib
import os

# Load data
df = pd.read_csv('synthetic_personality_data.csv')

# Features and target columns
feature_cols = [f'Q{i}' for i in range(1, 26)]
target_cols = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']

X = df[feature_cols]

os.makedirs('saved_models', exist_ok=True)
os.makedirs('saved_encoders', exist_ok=True)

models = {}
encoders = {}


# Train and evaluate a model for each trait
for trait in target_cols:
    print(f"\nTraining model for trait: {trait}")
    
    y = df[trait]
    
    # Encode target labels to numeric
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )
    
    # Initialize and train Random Forest
    # clf = RandomForestClassifier(n_estimators=100, random_state=42)
    # clf.fit(X_train, y_train)

    # Initialize Logistic Regression model
    clf = LogisticRegression(max_iter=200, random_state=42, multi_class='ovr')
    clf.fit(X_train, y_train)

     # Initialize KNN classifier (k=5)
    # clf = KNeighborsClassifier(n_neighbors=5)
    # clf.fit(X_train, y_train)
    
    # Predict and evaluate
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=le.classes_))

#randomforest accurcy 79
#logictic regression is 88
#knn is 67
    model_filename = f'saved_models/{trait}_logistic_model.joblib'
    encoder_filename = f'saved_encoders/{trait}_label_encoder.joblib'
    
    joblib.dump(clf, model_filename)
    joblib.dump(le, encoder_filename)
    
    # Save in dictionaries for later use (optional)
    models[trait] = clf
    encoders[trait] = le

print("\nAll models and encoders saved successfully!")

   
