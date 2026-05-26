import warnings
warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

data = pd.read_csv("dataset/titanic.csv")
data.drop(columns='Cabin', inplace=True)
data['Age'].fillna(data['Age'].mean(), inplace=True)
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)
data.replace({'Sex': {'male': 0, 'female': 1}, 'Embarked': {'S': 0, 'C': 1, 'Q': 2}}, inplace=True)

X = data.drop(columns=["PassengerId", "Name", "Ticket", "Survived"])
Y = data['Survived']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

CV_FOLDS = 5
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

model_configs = [
    ('Logistic Regression', LogisticRegression(max_iter=1000, random_state=42)),
    ('Decision Tree',       DecisionTreeClassifier(random_state=42)),
    ('Random Forest',       RandomForestClassifier(n_estimators=100, random_state=42)),
    ('Naive Bayes',         GaussianNB()),
]

results = {}
for model_name, clf in model_configs:
    # --- hold-out метрики ---
    clf.fit(X_train, Y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]
    report = classification_report(Y_test, y_pred, output_dict=True)
    wavg = report['weighted avg']

    # --- кросс-валидация (StratifiedKFold, 5 фолдов) ---
    cv_scores = cross_validate(
        clf, X, Y, cv=cv,
        scoring=['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted', 'roc_auc'],
    )

    results[model_name] = {
        'accuracy'     : accuracy_score(Y_test, y_pred),
        'precision'    : wavg['precision'],
        'recall'       : wavg['recall'],
        'f1'           : wavg['f1-score'],
        'roc_auc'      : roc_auc_score(Y_test, y_prob),
        'cv_accuracy'  : cv_scores['test_accuracy'].mean(),
        'cv_f1'        : cv_scores['test_f1_weighted'].mean(),
        'cv_roc_auc'   : cv_scores['test_roc_auc'].mean(),
        'cm'           : confusion_matrix(Y_test, y_pred),
        'report'       : classification_report(Y_test, y_pred),
        'cv_scores'    : cv_scores,
    }

    r = results[model_name]
    print(f"\n{'='*60}")
    print(f"  MODEL: {model_name}")
    print(f"{'='*60}")
    print(f"  [Hold-out]")
    print(f"    Accuracy : {r['accuracy']:.4f}")
    print(f"    ROC-AUC  : {r['roc_auc']:.4f}")
    print(r['report'])
    print("  Confusion Matrix:")
    print(r['cm'])
    print(f"\n  [Cross-validation, StratifiedKFold k={CV_FOLDS}]")
    print(f"    CV Accuracy : {r['cv_accuracy']:.4f}  "
          f"(folds: {[round(s,4) for s in cv_scores['test_accuracy']]})")
    print(f"    CV F1       : {r['cv_f1']:.4f}  "
          f"(folds: {[round(s,4) for s in cv_scores['test_f1_weighted']]})")
    print(f"    CV ROC-AUC  : {r['cv_roc_auc']:.4f}  "
          f"(folds: {[round(s,4) for s in cv_scores['test_roc_auc']]})")

# --- итоговая таблица сравнения ---
comparison = {
    name: {
        'Accuracy (hold-out)' : r['accuracy'],
        'Precision (hold-out)': r['precision'],
        'Recall (hold-out)'   : r['recall'],
        'F1 (hold-out)'       : r['f1'],
        'ROC-AUC (hold-out)'  : r['roc_auc'],
        'CV Accuracy'         : r['cv_accuracy'],
        'CV F1'               : r['cv_f1'],
        'CV ROC-AUC'          : r['cv_roc_auc'],
    }
    for name, r in results.items()
}

df_compare = pd.DataFrame(comparison).T.round(4)

best_model = df_compare['CV F1'].idxmax()

print(f"\n{'='*60}")
print("COMPARISON TABLE")
print(f"{'='*60}")
print(df_compare.to_string())
print(f"\nBest model (by CV F1): {best_model}")
