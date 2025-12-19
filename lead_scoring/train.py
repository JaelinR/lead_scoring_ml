# train.py

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from lead_scoring.features import construct_preprocessor
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


preprocessor = construct_preprocessor()
def logistic_regression_train(df):
    X = df.drop(columns=['booked'])
    y = df['booked']
    
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight='balanced'))
        ]
    )
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test

def random_forest_train(df):
    X = df.drop(columns=['booked'])
    y = df['booked']
    
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=200, class_weight='balanced'))
        ]
    )
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test