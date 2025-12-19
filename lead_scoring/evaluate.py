# evaluate.py

from sklearn.metrics import precision_score, recall_score, roc_auc_score

def precision(model, X_test, y_test):
    y_pred = model.predict(X_test)
    score = precision_score(y_test, y_pred, average='weighted')
    return score 

def recall(model, X_test, y_test):
    y_pred = model.predict(X_test)
    score = recall_score(y_test, y_pred, average='weighted')
    return score

def roc_auc(model, X_test, y_test):
    y_proba = model.predict_proba(X_test)[:, 1]
    score = roc_auc_score(y_test, y_proba, average='weighted')
    return score

