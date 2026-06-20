import pandas as pd 

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

from preprocessing import preprocess

df = pd.read_csv("data/heart.csv", header=None, na_values='?')

df.columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
               "exang", "oldpeak", "slope", "ca", "thal", "target"]

df["target"] = (df["target"] > 0).astype(int)

df = preprocess(df)

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

imputer = Pipeline([
    ('imputer', SimpleImputer(strategy='median'))
])

cols = ["ca","thal"]

X_train[cols] = imputer.fit_transform(X_train[cols])
X_test[cols] = imputer.transform(X_test[cols])

#특성 선택
feature_names = X_train.columns

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42)

rf.fit(X_train, y_train)

selector = SelectFromModel(rf, prefit=True)

X_train = selector.transform(X_train)
X_test = selector.transform(X_test)

selected_features = feature_names[selector.get_support()]

print("선택된 특성:", selected_features)

#3개 학습 비교

#Logistic Regression

from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(random_state=42)
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

#SVC
from sklearn.svm import SVC

svc = SVC(random_state=42)
svc.fit(X_train, y_train)

y_pred_svc = svc.predict(X_test)

#Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate_model(model_name, y_true, y_pred):
    print(model_name)

    print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1 Score:", f1_score(y_true, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print()

evaluate_model("Logistic Regression", y_test, y_pred_lr)
evaluate_model("SVC", y_test, y_pred_svc)
evaluate_model("Random Forest", y_test, y_pred_rf)

#5-fold 교차 검증

from sklearn.model_selection import cross_val_score

cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='balanced_accuracy')

print("5-Fold Cross Validation")
print("각 Fold 점수:", cv_scores)
print("평균 점수:", cv_scores.mean())
print("표준 편차:", cv_scores.std())

print()

#Grid Search CV

from sklearn.model_selection import GridSearchCV
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5, 10],        
}

grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=42), param_grid=param_grid, cv=5, scoring='balanced_accuracy', n_jobs=-1)

grid_search.fit(X_train, y_train)

print("최적의 파라미터")
print(grid_search.best_params_)

print()

print("최고 Balanced Accuracy")
print(grid_search.best_score_)
print()

best_rf = grid_search.best_estimator_

y_pred_best_rf = best_rf.predict(X_test)

print("Balanced Accuracy (Best Random Forest):", balanced_accuracy_score(y_test, y_pred_best_rf))
print("Precision (Best Random Forest):", precision_score(y_test, y_pred_best_rf))
print("Recall (Best Random Forest):", recall_score(y_test, y_pred_best_rf)) 
print("F1 Score (Best Random Forest):", f1_score(y_test, y_pred_best_rf))

print("Confusion Matrix")
print(confusion_matrix(y_test, y_pred_best_rf))

import joblib
import os

os.makedirs("models", exist_ok=True)

joblib.dump(best_rf, "models/model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(imputer, "models/imputer.pkl")
joblib.dump(selector, "models/selector.pkl")
joblib.dump(list(cols), "models/impute_cols.pkl")
joblib.dump(list(feature_names), "models/feature_names.pkl")

print("모델 및 전처리기 저장 완료")

import mlflow
import mlflow.sklearn

with mlflow.start_run(run_name="Logistic Regression"):
    mlflow.log_param("model", "Logistic Regression")
    mlflow.log_param("random_state", 42)

    mlflow.log_metric("balanced_accuracy", balanced_accuracy_score(y_test, y_pred_lr))
    mlflow.log_metric("precision", precision_score(y_test, y_pred_lr))
    mlflow.log_metric("recall", recall_score(y_test, y_pred_lr))
    mlflow.log_metric("f1", f1_score(y_test, y_pred_lr))

    mlflow.sklearn.log_model(sk_model=lr, name="model")

with mlflow.start_run(run_name="SVC"):
    mlflow.log_param("model", "SVC")
    mlflow.log_param("random_state", 42)

    mlflow.log_metric("balanced_accuracy", balanced_accuracy_score(y_test, y_pred_svc))
    mlflow.log_metric("precision", precision_score(y_test, y_pred_svc))
    mlflow.log_metric("recall", recall_score(y_test, y_pred_svc))
    mlflow.log_metric("f1", f1_score(y_test, y_pred_svc))

    mlflow.sklearn.log_model(sk_model=svc, name="model")

with mlflow.start_run(run_name="Random Forest"):
    mlflow.log_param("model", "Random Forest")
    mlflow.log_param("random_state", 42)

    mlflow.log_metric("balanced_accuracy", balanced_accuracy_score(y_test, y_pred_rf))
    mlflow.log_metric("precision", precision_score(y_test, y_pred_rf))
    mlflow.log_metric("recall", recall_score(y_test, y_pred_rf))
    mlflow.log_metric("f1", f1_score(y_test, y_pred_rf))

    mlflow.sklearn.log_model(sk_model=rf_model, name="model")

"""
Radom Forset 기반 특성 선택을 수행한 결과 age,cp,trestbps,chol,thalach,oldpeak,ca,thal 선택되었습니다.
심장질환 예측에 중요한 변수로 판단되어 이후 모델 학습에 사용했습니다.
세 가지 모델을 비교해서 가장 좋은 모델을 Random Forest로 선택했습니다.
Radom Forest 모델에서 Balanced Accuracy, Precision, F1-Score가 가장 높아서 전체적인 예측 성능이 가장 우수했습니다.
심장병 예측에서는 FN를 줄이기 위해 Recall이 가장 중요합니다.여기서는 Logistic Regression의 재현율이 가장 높았습니다
하지만 Recall과 Precision을 함께 평가한 F1-Score가 Random Forest가 더 좋아서 선택했습니다 
이후 5번 교차검증을 통해 80% 수준의 성능이 나왔습니다
"""


