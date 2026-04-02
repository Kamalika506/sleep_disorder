import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import os

# 1. Load Data
df = pd.read_csv('Sleep_health_and_lifestyle_dataset.csv')
df['Sleep Disorder'] = df['Sleep Disorder'].fillna('None')

# 2. Preprocess (Same as Training)
df[['Systolic', 'Diastolic']] = df['Blood Pressure'].str.split('/', expand=True).astype(int)
df['BMI Category'] = df['BMI Category'].replace('Normal Weight', 'Normal')
df = df.drop_duplicates()

X = df.drop(['Person ID', 'Sleep Disorder', 'Blood Pressure'], axis=1)
y = df['Sleep Disorder']

# 3. Define Pipeline
categorical_features = ['Gender', 'Occupation', 'BMI Category']
numeric_features = X.columns.drop(categorical_features).tolist()

transformer = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
])

# Champion Model: Voting Classifier
model = VotingClassifier(
    estimators=[
        ('rf', RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)),
        ('gb', GradientBoostingClassifier(random_state=42)),
        ('svm', SVC(probability=True, C=10, kernel='rbf', random_state=42))
    ],
    voting='soft'
)

# Implementation with SMOTE
pipeline = ImbPipeline(steps=[
    ('preprocessor', transformer),
    ('smote', SMOTE(random_state=42)),
    ('model', model)
])

# 4. Train
print("Training the final production model...")
pipeline.fit(X, y)

# 5. Export
os.makedirs('model', exist_ok=True)
joblib.dump(pipeline, 'model/model.pkl')
print("Model saved to model/model.pkl successfully!")
