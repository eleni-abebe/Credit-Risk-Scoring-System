#Load the dataset from your data/raw/ folder
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib

df=pd.read_csv('../data/raw/german_credit_data.csv', encoding='latin1')
"""
#Print the first few rows (head)
print(df.head(5))
#Check basic info (df.info())
print(df.describe())
print(df.info())

#Check missing values (df.isna().sum())
print(df.isna().sum())
#Identify the target column name
print(df['Risk'].value_counts())

#Print the distribution of the target column
df['Risk'].value_counts(normalize=True)  # percentages


# identify the numerical vs catagorical features
#trying to adjust the numerical features

# ----- 2. One-Hot Encoding (for nominal feature) -----
df = pd.get_dummies(df, columns=['Housing', 'Saving accounts', 'Checking account', 'Purpose'])

 #Scale Numeric Features
scaler = StandardScaler()
df['Credit amount scaled'] = scaler.fit_transform(df[['Credit amount']])
df['Duration scaled'] = scaler.fit_transform(df[['Duration']])



"""
# Fill missing categorical values with 'Unknown'
df['Saving accounts'] = df['Saving accounts'].fillna('Unknown')
df['Checking account'] = df['Checking account'].fillna('Unknown')
print(df.isna().sum())
#feature engineering
df['Real credit'] = df['Age']* df['Credit amount']
#Create Preprocessing Pipeline


# ---------------------------
# 1. Identify feature groups
# ---------------------------

numeric_features = [
    'Age',
    'Credit amount',
    'Duration',
    'Real credit'
]

categorical_features = [
    'Sex',
    'Job',
    'Housing',
    'Saving accounts',
    'Checking account',
    'Purpose'
]

# ---------------------------
# 2. Define transformations
# ---------------------------
# ----- 1. Label Encoding (for ordinal feature) -----
le = LabelEncoder()
df['Risk encoded'] = le.fit_transform(df['Risk'])  # good=1, bad=0
df['Sex enc']=le.fit_transform(df['Sex'])


numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# ---------------------------
# 3. Build Preprocessing Pipeline
# ---------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

#train test split
X=df.drop(columns=['Risk encoded', 'Risk'])
y=df['Risk encoded']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

#Apply the preprocessing pipeline and train your first model.


# -----  Apply preprocessing -----
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Create pipeline
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
])

# 2. Fit pipeline on training data
pipeline.fit(X_train, y_train)

# 3. Save pipeline
joblib.dump(pipeline, '../model/credit_risk_pipeline.pkl')


# 4. Load pipeline
loaded_pipeline = joblib.load('credit_risk_pipeline.pkl')

# 5. Predict
y_pred = loaded_pipeline.predict(X_test)

# 6. Evaluate
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1-score:", f1_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


#plotting
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Bad', 'Good'], yticklabels=['Bad', 'Good'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix Heatmap')
plt.show()