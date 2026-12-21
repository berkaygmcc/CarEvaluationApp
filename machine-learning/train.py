import pandas as pd
import joblib
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_curve, auc
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency



# Dataset Column Names
columns = [
    "buying",
    "maint",
    "doors",
    "persons",
    "lug_boot",
    "safety",
    "class"
]


# Load Dataset
data = pd.read_csv("data/car.data", names=columns, header=None)

# Separate Features and Target
x = data.drop("class", axis=1)
y = data["class"]

# Split Dataset into Training and Test Sets
x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8, test_size=0.2, random_state=42, stratify=y)


# EDA
print("\nTRAINING DATA INFORMATION")
print(x_train.info())

print("\nMISSING VALUES")
print(x_train.isnull().sum())

print("\nTARGET CLASS DISTRIBUTION")
print(y_train.value_counts())

print("\nTARGET CLASS PERCENTAGES")
print(y_train.value_counts(normalize=True) * 100)

# Feature Distribution Analysis
print("\nFEATURE DISTRIBUTION ANALYSIS")
for column in x_train.columns:
    print("\n", column)
    print(x_train[column].value_counts())

# Check Unique Feature Values
print("\nCHECK UNIQUE FEATURE VALUES")
for column in x_train.columns:
    print("\n", column)
    print(column, ":", x_train[column].unique())    

# Analyze Categorical Feature Relationships (Cramér's V)
print("\nANALYZE CATEGORICAL FEATURE RELATIONSHIPS")
for column in x_train.columns:
    contingency_table = pd.crosstab(x_train[column], y_train)
    chi2, p, dof, expected = chi2_contingency(contingency_table)

    n = contingency_table.sum().sum()
    min_dimension = min(contingency_table.shape) - 1

    cramers_v = (chi2 / (n * min_dimension)) ** 0.5

    print(column, ":", cramers_v)    

# Analyze Relationships Between Features
print("\nANALYZE RELATIONSHIPS BETWEEN FEATURES")
for i in range(len(x_train.columns)):
    for j in range(i + 1, len(x_train.columns)):

        contingency_table = pd.crosstab(x_train[x_train.columns[i]], x_train[x_train.columns[j]])
        chi2, p, dof, expected = chi2_contingency(contingency_table)

        n = contingency_table.sum().sum()
        min_dimension = min(contingency_table.shape) - 1

        cramers_v = (chi2 / (n * min_dimension)) ** 0.5

        print(x_train.columns[i], "-", x_train.columns[j], ":", cramers_v)

# Check Duplicate Records
print("\nCHECK DUPLICATE RECORDS")
training_data = pd.concat([x_train, y_train], axis=1)
print("Duplicate Records:", training_data.duplicated().sum())

# Define Machine Learning Pipelines
decision_tree = Pipeline([("encoder", OneHotEncoder(handle_unknown="ignore")), ("model", DecisionTreeClassifier(random_state=42))])

random_forest = Pipeline([("encoder", OneHotEncoder(handle_unknown="ignore")), ("model", RandomForestClassifier(n_estimators=100, random_state=42))])

knn = Pipeline([("encoder", OneHotEncoder(handle_unknown="ignore")), ("model", KNeighborsClassifier(n_neighbors=5))])

# Check Invalid Categories
print("\nCHECK INVALID CATEGORIES")
allowed_values = {
    "buying": ["vhigh", "high", "med", "low"],
    "maint": ["vhigh", "high", "med", "low"],
    "doors": ["2", "3", "4", "5more"],
    "persons": ["2", "4", "more"],
    "lug_boot": ["small", "med", "big"],
    "safety": ["low", "med", "high"]
}

for column in x_train.columns:
    invalid_values = set(x_train[column].unique()) - set(allowed_values[column])
    print(column, ":", invalid_values)


# 5-Fold Cross Validation
cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Define Evaluation Metrics
scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]

# Hyperparameter Tuning

# Decision Tree Tuning
decision_tree_params = { "model__max_depth": [None, 5, 10, 15, 20], "model__min_samples_split": [2, 5, 10]}

decision_tree_search = GridSearchCV( decision_tree, decision_tree_params, cv=cross_validation, scoring="f1_macro")

start_time = time.perf_counter()

decision_tree_search.fit(x_train, y_train)

decision_tree_time = time.perf_counter() - start_time

print("Decision Tree GridSearchCV Time:", round(decision_tree_time, 2), "seconds")

print("\nDECISION TREE TUNING")
print("Best Parameters:", decision_tree_search.best_params_)
print("Best Macro F1:", decision_tree_search.best_score_)

# Random Forest Tuning
random_forest_params = {"model__n_estimators": [100, 200], "model__max_depth": [None, 10, 20], "model__min_samples_split": [2, 5]}

random_forest_search = GridSearchCV(random_forest,random_forest_params, cv=cross_validation, scoring="f1_macro")

start_time = time.perf_counter()

random_forest_search.fit(x_train, y_train)

random_forest_time = time.perf_counter() - start_time

print("Random Forest GridSearchCV Time:", round(random_forest_time, 2), "seconds")

print("\nRANDOM FOREST TUNING")
print("Best Parameters:", random_forest_search.best_params_)
print("Best Macro F1:", random_forest_search.best_score_)

# KNN Tuning
knn_params = {"model__n_neighbors": [3, 5, 7, 9, 11], "model__weights": ["uniform", "distance"]}

knn_search = GridSearchCV(knn, knn_params, cv=cross_validation, scoring="f1_macro",)

start_time = time.perf_counter()

knn_search.fit(x_train, y_train)

knn_time = time.perf_counter() - start_time

print("KNN GridSearchCV Time:", round(knn_time, 2), "seconds")


print("\nKNN TUNING")
print("Best Parameters:", knn_search.best_params_)
print("Best Macro F1:", knn_search.best_score_)

# Best Models 
decision_tree = decision_tree_search.best_estimator_
random_forest = random_forest_search.best_estimator_
knn = knn_search.best_estimator_


# Evaluate
decision_tree_scores = cross_validate(decision_tree, x_train, y_train, cv=cross_validation, scoring=scoring, return_train_score=True)
random_forest_scores = cross_validate(random_forest, x_train, y_train, cv=cross_validation, scoring=scoring, return_train_score=True)
knn_scores = cross_validate(knn, x_train, y_train, cv=cross_validation, scoring=scoring, return_train_score=True)


# Cross Validation Results
print("\nCROSS VALIDATION RESULTS")

# Decision Tree Cross Validation Result
print("\nDECISION TREE CROSS VALIDATION")
print("Training Accuracy:", decision_tree_scores["train_accuracy"].mean())
print("Validation Accuracy:", decision_tree_scores["test_accuracy"].mean())
print("Precision:", decision_tree_scores["test_precision_macro"].mean())
print("Recall:", decision_tree_scores["test_recall_macro"].mean())
print("Training F1-Score:", decision_tree_scores["train_f1_macro"].mean())
print("Validation F1-Score:", decision_tree_scores["test_f1_macro"].mean())

# Standard Deviation
print("Accuracy Std:", decision_tree_scores["test_accuracy"].std())
print("Precision Std:", decision_tree_scores["test_precision_macro"].std())
print("Recall Std:", decision_tree_scores["test_recall_macro"].std())
print("F1 Std:", decision_tree_scores["test_f1_macro"].std())


# Random Forest Cross Validation Result
print("\nRANDOM FOREST CROSS VALIDATION")
print("Training Accuracy:", random_forest_scores["train_accuracy"].mean())
print("Validation Accuracy:", random_forest_scores["test_accuracy"].mean())
print("Precision:", random_forest_scores["test_precision_macro"].mean())
print("Recall:", random_forest_scores["test_recall_macro"].mean())
print("Training F1-Score:", random_forest_scores["train_f1_macro"].mean())
print("Validation F1-Score:", random_forest_scores["test_f1_macro"].mean())

# Standard Deviation
print("Accuracy Std:", random_forest_scores["test_accuracy"].std())
print("Precision Std:", random_forest_scores["test_precision_macro"].std())
print("Recall Std:", random_forest_scores["test_recall_macro"].std())
print("F1 Std:", random_forest_scores["test_f1_macro"].std())


# KNN Cross Validation Result
print("\nKNN CROSS VALIDATION")
print("Training Accuracy:", knn_scores["train_accuracy"].mean())
print("Validation Accuracy:", knn_scores["test_accuracy"].mean())
print("Precision:", knn_scores["test_precision_macro"].mean())
print("Recall:", knn_scores["test_recall_macro"].mean())
print("Training F1-Score:", knn_scores["train_f1_macro"].mean())
print("Validation F1-Score:", knn_scores["test_f1_macro"].mean())

# Standard Deviation
print("Accuracy Std:", knn_scores["test_accuracy"].std())
print("Precision Std:", knn_scores["test_precision_macro"].std())
print("Recall Std:", knn_scores["test_recall_macro"].std())
print("F1 Std:", knn_scores["test_f1_macro"].std())



# Baseline Model
dummy_model = DummyClassifier(strategy="most_frequent")

dummy_scores = cross_validate(dummy_model, x_train, y_train, cv=cross_validation, scoring=scoring, return_train_score=True)

print("\nDUMMY BASELINE CROSS VALIDATION")

print("Training Accuracy:", dummy_scores["train_accuracy"].mean())
print("Validation Accuracy:", dummy_scores["test_accuracy"].mean())
print("Training F1-Score:", dummy_scores["train_f1_macro"].mean())
print("Validation F1-Score:", dummy_scores["test_f1_macro"].mean())
print("Accuracy Std:", dummy_scores["test_accuracy"].std())
print("Precision Std:", dummy_scores["test_precision_macro"].std())
print("Recall Std:", dummy_scores["test_recall_macro"].std())
print("F1 Std:", dummy_scores["test_f1_macro"].std())



# Final Test Evaluation
decision_tree_predictions = decision_tree.predict(x_test)

print("\nDECISION TREE TEST RESULTS")
print("Accuracy:", accuracy_score(y_test, decision_tree_predictions))
print("Precision:", precision_score(y_test, decision_tree_predictions, average="macro", zero_division=0))
print("Recall:", recall_score(y_test, decision_tree_predictions, average="macro", zero_division=0))
print("F1-Score:", f1_score(y_test, decision_tree_predictions, average="macro", zero_division=0))

random_forest_predictions = random_forest.predict(x_test)

print("\nRANDOM FOREST TEST RESULTS")
print("Accuracy:", accuracy_score(y_test, random_forest_predictions))
print("Precision:", precision_score(y_test, random_forest_predictions, average="macro", zero_division=0))
print("Recall:", recall_score(y_test, random_forest_predictions, average="macro", zero_division=0))
print("F1-Score:", f1_score(y_test, random_forest_predictions, average="macro", zero_division=0))

knn_predictions = knn.predict(x_test)

print("\nKNN TEST RESULTS")
print("Accuracy:", accuracy_score(y_test, knn_predictions))
print("Precision:", precision_score(y_test, knn_predictions, average="macro", zero_division=0))
print("Recall:", recall_score(y_test, knn_predictions, average="macro", zero_division=0))
print("F1-Score:", f1_score(y_test, knn_predictions, average="macro", zero_division=0))


# Dummy Baseline Test Evaluation
dummy_model = DummyClassifier(strategy="most_frequent")
dummy_model.fit(x_train, y_train)

dummy_predictions = dummy_model.predict(x_test)

print("\nDUMMY BASELINE TEST RESULTS")
print("Accuracy:", accuracy_score(y_test, dummy_predictions))
print("Precision:", precision_score(y_test, dummy_predictions, average="macro", zero_division=0))
print("Recall:", recall_score(y_test, dummy_predictions, average="macro", zero_division=0))
print("F1-Score:", f1_score(y_test, dummy_predictions, average="macro", zero_division=0))

# Confusion Matrix

# Decision Tree Confusion Matrix
cm = confusion_matrix(y_test, decision_tree_predictions, labels=decision_tree.classes_)

display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=decision_tree.classes_)

display.plot(cmap="Blues", values_format="d")

plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.show();


# Random Forest Confusion Matrix
cm = confusion_matrix(y_test, random_forest_predictions, labels=random_forest.classes_)

display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=random_forest.classes_)

display.plot(cmap="Blues", values_format="d")

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.show();


# KNN Confusion Matrix
cm = confusion_matrix(y_test, knn_predictions, labels=knn.classes_)

display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=knn.classes_)

display.plot(cmap="Blues", values_format="d")

plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.show();


# ROC Curve

# Decision Tree ROC Curve
y_test_binarized = label_binarize(y_test, classes=decision_tree.classes_)


y_test_probabilities = decision_tree.predict_proba(x_test)

plt.figure(figsize=(8, 6))


for i, class_name in enumerate(decision_tree.classes_):

    fpr, tpr, thresholds = roc_curve(y_test_binarized[:, i], y_test_probabilities[:, i])

    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"{class_name} (AUC = {roc_auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guess")

plt.title("Decision Tree ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid()

plt.tight_layout()

plt.show();


# Random Forest ROC Curve
y_test_binarized = label_binarize(y_test, classes=random_forest.classes_)


y_test_probabilities = random_forest.predict_proba(x_test)

plt.figure(figsize=(8, 6))


for i, class_name in enumerate(random_forest.classes_):

    fpr, tpr, thresholds = roc_curve(y_test_binarized[:, i], y_test_probabilities[:, i])

    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"{class_name} (AUC = {roc_auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guess")

plt.title("Random Forest ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid()

plt.tight_layout()

plt.show();


# KNN ROC Curve
y_test_binarized = label_binarize(y_test, classes=knn.classes_)


y_test_probabilities = knn.predict_proba(x_test)

plt.figure(figsize=(8, 6))


for i, class_name in enumerate(knn.classes_):

    fpr, tpr, thresholds = roc_curve(y_test_binarized[:, i], y_test_probabilities[:, i])

    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"{class_name} (AUC = {roc_auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guess")

plt.title("KNN ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid()

plt.tight_layout()

plt.show();


 
# PR Curve

# Decision Tree PR Curve
y_test_binarized = label_binarize(y_test, classes=decision_tree.classes_)
y_test_probabilities = decision_tree.predict_proba(x_test)

plt.figure(figsize=(8, 6))

for i, class_name in enumerate(decision_tree.classes_):

    precision, recall, thresholds = precision_recall_curve(y_test_binarized[:, i], y_test_probabilities[:, i])

    average_precision = average_precision_score(y_test_binarized[:, i], y_test_probabilities[:, i])

    plt.plot(recall, precision, label=f"{class_name} (AP = {average_precision:.3f})")

    class_prevalence = y_test_binarized[:, i].mean()

    plt.axhline(y=class_prevalence, linestyle=":", alpha=0.5)

plt.title("Decision Tree Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid()

plt.tight_layout()

plt.show();


# Random Forest PR Curve
y_test_binarized = label_binarize(y_test, classes=random_forest.classes_)
y_test_probabilities = random_forest.predict_proba(x_test)

plt.figure(figsize=(8, 6))

for i, class_name in enumerate(random_forest.classes_):

    precision, recall, thresholds = precision_recall_curve(y_test_binarized[:, i], y_test_probabilities[:, i])

    average_precision = average_precision_score(y_test_binarized[:, i], y_test_probabilities[:, i])

    plt.plot(recall, precision, label=f"{class_name} (AP = {average_precision:.3f})")

    class_prevalence = y_test_binarized[:, i].mean()

    plt.axhline(y=class_prevalence, linestyle=":", alpha=0.5)

plt.title("Random Forest Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid()

plt.tight_layout()

plt.show();


# KNN PR Curve
y_test_binarized = label_binarize(y_test, classes=knn.classes_)
y_test_probabilities = knn.predict_proba(x_test)

plt.figure(figsize=(8, 6))

for i, class_name in enumerate(knn.classes_):

    precision, recall, thresholds = precision_recall_curve(y_test_binarized[:, i], y_test_probabilities[:, i])

    average_precision = average_precision_score(y_test_binarized[:, i], y_test_probabilities[:, i])

    plt.plot(recall, precision, label=f"{class_name} (AP = {average_precision:.3f})")

    class_prevalence = y_test_binarized[:, i].mean()

    plt.axhline(y=class_prevalence, linestyle=":", alpha=0.5)

plt.title("KNN Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid()


plt.tight_layout()

plt.show();


# Error Analysis - Class Based

def analyze_class_errors(model_name, predictions):

    error_data = pd.DataFrame({
        "Actual": y_test.reset_index(drop=True),
        "Predicted": predictions
    })

    error_data["Is_Error"] = (
        error_data["Actual"] != error_data["Predicted"]
    )

    class_errors = error_data.groupby("Actual").agg(Total=("Is_Error", "size"), Errors=("Is_Error", "sum"), Error_Rate=("Is_Error", "mean"))
    

    class_errors["Error_Rate"] *= 100

    print(f"\n{model_name} - CLASS ERROR ANALYSIS")
    print(class_errors)


analyze_class_errors("Decision Tree", decision_tree_predictions)
analyze_class_errors("Random Forest", random_forest_predictions)
analyze_class_errors("KNN", knn_predictions)

# Error Analysis - Confused Class Pairs

def analyze_confused_classes(model_name, predictions):

    error_data = pd.DataFrame({
        "Actual": y_test.reset_index(drop=True),
        "Predicted": predictions
    })

    wrong_predictions = error_data[
        error_data["Actual"] != error_data["Predicted"]
    ]

    confused_classes = wrong_predictions.groupby(
        ["Actual", "Predicted"]
    ).size().sort_values(ascending=False)

    print(f"\n{model_name} - CONFUSED CLASS PAIRS")
    print(confused_classes)


analyze_confused_classes("Decision Tree", decision_tree_predictions)
analyze_confused_classes("Random Forest", random_forest_predictions)
analyze_confused_classes("KNN", knn_predictions)

# Error Analysis - Feature Based

def analyze_feature_errors(model_name, predictions):

    error_data = x_test.reset_index(drop=True).copy()

    error_data["Actual"] = y_test.reset_index(drop=True)
    error_data["Predicted"] = predictions

    error_data["Is_Error"] = (
        error_data["Actual"] != error_data["Predicted"]
    )

    features = [
        "buying",
        "maint",
        "doors",
        "persons",
        "lug_boot",
        "safety"
    ]

    print(f"\n{model_name} - FEATURE ERROR ANALYSIS")

    for feature in features:

        feature_errors = error_data.groupby(feature).agg(Total=("Is_Error", "size"), Errors=("Is_Error", "sum"), Error_Rate=("Is_Error", "mean"))

        feature_errors["Error_Rate"] *= 100

        print(f"\nFeature: {feature}")
        print(feature_errors)

analyze_feature_errors("Decision Tree", decision_tree_predictions)
analyze_feature_errors("Random Forest", random_forest_predictions)
analyze_feature_errors("KNN", knn_predictions)

# Permutation Importance
def analyze_feature_importance(model_name, model):

    importance = permutation_importance(model, x_test, y_test, scoring="f1_macro", n_repeats=10, random_state=42)

    importance_data = pd.DataFrame({"Feature": x_test.columns, "Importance": importance.importances_mean, "Std": importance.importances_std})

    importance_data = importance_data.sort_values(by="Importance", ascending=False)

    print(f"\n{model_name} - PERMUTATION IMPORTANCE")
    print(importance_data)

analyze_feature_importance("Decision Tree", decision_tree)
analyze_feature_importance("Random Forest", random_forest)
analyze_feature_importance("KNN", knn)

# Save Trained Models
joblib.dump(decision_tree, "models/decision_tree.pkl")
joblib.dump(random_forest, "models/random_forest.pkl")
joblib.dump(knn, "models/knn.pkl")


