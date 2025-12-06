import pandas as pd
import os
import numpy as np
import textwrap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

#Path to deliverable 4's cleaned model ready dataset
excel_path = r"C:\Users\mitch\OneDrive - Eduvos\School\Year Three\Block 4\Research\Mitch\outputs\clean_dataset_model_ready.xlsx"
out_dir =  r"C:\Users\mitch\OneDrive - Eduvos\School\Year Three\Block 4\Research\Mitch\Deliverable_5_outputs"
os.makedirs(out_dir, exist_ok=True)
df = pd.read_excel(excel_path)

#Get target columns 
target_binned = "target_binned"
target_original = "target_original"

X = df.drop(columns=[target_binned, target_original])
y = df[target_binned]

#Split dataset, including stratify y
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#Setup numeric and categotical columns
numeric_cols = [c for c in X if pd.api.types.is_numeric_dtype(df[c])]
categorical_cols = [c for c in X if c not in numeric_cols]

#Start preprocessing
#------------------------------------------------------------------------------------------
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocess = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ]
)
#------------------------------------------------------------------------------------------

#Setup hyperparameters to generate multiple models
#------------------------------------------------------------------------------------------
#Logistic Regression hyperparameters
max_iters = [100,200,300,400,500]
c_val = [0.001, 0.01, 0.1, 1, 10]

#Random Forest hyperparameters
estimators = [100, 200, 300, 400, 500, 600, 800, 1000]
max_depths = [None, 5, 10, 20]
min_samples_leaf = [1, 2, 4, 8]

#Hyperparameter for both models
class_weights = [None, 'balanced']
#------------------------------------------------------------------------------------------

#DF setup
#------------------------------------------------------------------------------------------
model_comparisons = pd.DataFrame(columns=[
    "Model", "Class_weight", "Max_iters", "C", "Estimators", "Max_depth",
    "Min_sample_leaf", "60%-69% Precision", "60%-69% Recall",
    "60%-69% F1-Score", "60%-69% Support", "70%-79% Precision", "70%-79% Recall",
    "70%-79% F1-Score", "70%-79% Support", "80%+ Precision", "80%+ Recall",
    "80%+ F1-Score", "80%+ Support", "Accuracy", "Macro Avg Precision", 
    "Macro Avg Recall", "Macro Avg F1-Score", "Macro Avg Suppourt",
    "Weighted Avg Precision", "Weighted Avg Recall", "Weighted Avg F1-Score",
    "Weighted Avg Suppourt"
])
#------------------------------------------------------------------------------------------

#Loops to generate multiple models for analysis with different parameters for optimisation
#------------------------------------------------------------------------------------------
#Logisic Regresssion
for c in c_val:
    for cw in class_weights:
        for iters in max_iters:
            pipe_logreg = Pipeline(steps=[
                ("prep", preprocess),
                ("model", LogisticRegression(max_iter=iters,
                                             C=c,
                                             class_weight=cw))
            ])
            pipe_logreg.fit(X_train, y_train)
            pred_lr = pipe_logreg.predict(X_test)
            r = classification_report(y_test, pred_lr, output_dict=True)
            row = {
                "Model": "Logistic Regression",
                "Class_weight" : cw,
                "Max_iters" : iters,
                "C" : c,
                "Estimators" : "None",
                "Max_depth": "None",
                "Min_sample_leaf": "None",
                
                
                "60%-69% Precision": r['60–69%']['precision'],
                "60%-69% Recall": r['60–69%']['recall'],
                "60%-69% F1-Score": r['60–69%']['f1-score'],
                "60%-69% Support": r['60–69%']['support'],
            
                "70%-79% Precision": r['70–79%']['precision'],
                "70%-79% Recall": r['70–79%']['recall'],
                "70%-79% F1-Score": r['70–79%']['f1-score'],
                "70%-79% Support": r['70–79%']['support'],
            
                "80%+ Precision": r['80%+']['precision'],
                "80%+ Recall": r['80%+']['recall'],
                "80%+ F1-Score": r['80%+']['f1-score'],
                "80%+ Support": r['80%+']['support'],
            
                "Accuracy": r['accuracy'],
            
                "Macro Avg Precision": r['macro avg']['precision'],
                "Macro Avg Recall": r['macro avg']['recall'],
                "Macro Avg F1-Score": r['macro avg']['f1-score'],
                "Macro Avg Suppourt": r['macro avg']['support'],
            
                "Weighted Avg Precision": r['weighted avg']['precision'],
                "Weighted Avg Recall": r['weighted avg']['recall'],
                "Weighted Avg F1-Score": r['weighted avg']['f1-score'],
                "Weighted Avg Suppourt": r['weighted avg']['support']
            }
            #Add to dataframe
            model_comparisons = pd.concat([model_comparisons, pd.DataFrame([row])], ignore_index=True)
            
#Random Forest Classifier
for e in estimators:
    for cw in class_weights:
        for md in max_depths:
            for msl in min_samples_leaf:
                pipe_rf = Pipeline(steps=[
                    ("prep", preprocess),
                    ("model", RandomForestClassifier(n_estimators=e,
                                                     random_state=42,
                                                     n_jobs=-1, class_weight= cw,
                                                     max_depth=md,
                                                     min_samples_leaf= msl))
                ])
                pipe_rf.fit(X_train, y_train)
                pred_rf = pipe_rf.predict(X_test)
                r = classification_report(y_test, pred_rf, output_dict=True)
                row = {
                    "Model": "Random Forest",
                    "Class_weight" : cw,
                    "Max_iters" : "None",
                    "C" : "None",
                    "Estimators" : e,
                    "Max_depth": md,
                    "Min_sample_leaf": msl,
                    
                    
                    "60%-69% Precision": r['60–69%']['precision'],
                    "60%-69% Recall": r['60–69%']['recall'],
                    "60%-69% F1-Score": r['60–69%']['f1-score'],
                    "60%-69% Support": r['60–69%']['support'],
                
                    "70%-79% Precision": r['70–79%']['precision'],
                    "70%-79% Recall": r['70–79%']['recall'],
                    "70%-79% F1-Score": r['70–79%']['f1-score'],
                    "70%-79% Support": r['70–79%']['support'],
                
                    "80%+ Precision": r['80%+']['precision'],
                    "80%+ Recall": r['80%+']['recall'],
                    "80%+ F1-Score": r['80%+']['f1-score'],
                    "80%+ Support": r['80%+']['support'],
                
                    "Accuracy": r['accuracy'],
                
                    "Macro Avg Precision": r['macro avg']['precision'],
                    "Macro Avg Recall": r['macro avg']['recall'],
                    "Macro Avg F1-Score": r['macro avg']['f1-score'],
                    "Macro Avg Suppourt": r['macro avg']['support'],
                
                    "Weighted Avg Precision": r['weighted avg']['precision'],
                    "Weighted Avg Recall": r['weighted avg']['recall'],
                    "Weighted Avg F1-Score": r['weighted avg']['f1-score'],
                    "Weighted Avg Suppourt": r['weighted avg']['support']
                }
                #Add to dataframe
                model_comparisons = pd.concat([model_comparisons, pd.DataFrame([row])], ignore_index=True)

#
model_comparisons["Class_weight"] = model_comparisons["Class_weight"].apply(lambda x: "Unbalanced" if x in [None, "None"] else "Balanced")

#Save findings as csv
model_comparisons.to_csv(os.path.join(out_dir, "Full_model_comparisons.csv"), index=False)

#Section for graphing different models for comparison 
#------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------

#Balanced vs unbalanced Logistic Regresssion graph accuracy
#------------------------------------------------------------------------------------------
lr_df = model_comparisons[model_comparisons["Model"] == "Logistic Regression"]

plot_df = lr_df[[
    "Class_weight", 
    "Accuracy", 
    "Macro Avg F1-Score", 
    "Weighted Avg F1-Score"
]].copy()

plot_df_melted = plot_df.melt(id_vars="Class_weight",
                              var_name="Metric",
                              value_name="F1-Score")

plt.figure(figsize=(8,6))
sns.barplot(data=plot_df_melted, x="Metric", y="F1-Score", hue="Class_weight")
plt.title("Logistic Regression Overall F-1 Scores: Balanced Vs Unbalanced")
plt.ylim(0, 1)
plt.legend(title="Class Weight")
plt.tight_layout()
plt.savefig(out_dir + "\Logistic Regression Balanced Vs Unbalanced Overall")
plt.show()
#------------------------------------------------------------------------------------------

#Balanced vs unbalanced Logistic Regresssion graph per class
#------------------------------------------------------------------------------------------
plot_df = lr_df[[
    "Class_weight", 
    "60%-69% F1-Score", 
    "70%-79% F1-Score", 
    "80%+ F1-Score"
]].copy()

plot_df_melted = plot_df.melt(
    id_vars="Class_weight", 
    var_name="Target Class", 
    value_name="F1-Score"
)


# Plot grouped bar chart
plt.figure(figsize=(8,6))
sns.barplot(data=plot_df_melted, x="Target Class", y="F1-Score", hue="Class_weight")
plt.title("Logistic Regression F1-Score Per Class: Balanced Vs Unbalanced")
plt.ylim(0,1)
plt.legend(title="Class Weight")
plt.tight_layout()
plt.savefig(out_dir + "\Logistic Regression Balanced Vs Unbalanced per class")
plt.show()
#------------------------------------------------------------------------------------------

#Balanced Logistic Regresssion graph overall accuracy for c values
#------------------------------------------------------------------------------------------
lr_balanced_df = lr_df[
    (lr_df["Class_weight"] == "Balanced")
].copy()

plot_df = lr_df[[
    "C", 
    "Accuracy", 
    "Macro Avg F1-Score", 
    "Weighted Avg F1-Score"
]].copy()

plot_df_melted = plot_df.melt(
    id_vars=["C"], 
    value_vars=["Accuracy", "Macro Avg F1-Score", "Weighted Avg F1-Score"],
    var_name="Metric",
    value_name="F1-Score"
)

plt.figure(figsize=(8,6))
sns.barplot(data=plot_df_melted, x="C", y="F1-Score", hue="Metric")
plt.title("Balanced Logistic Regression Performance Vs C-Value")
plt.xlabel("C-Value (Inverse Regularization Strength)")
plt.ylim(0,1)
plt.legend(title="Metric")
plt.tight_layout()
plt.savefig(out_dir + "\Logistic Regression Balanced C-Values")
plt.show()
#------------------------------------------------------------------------------------------

#Balanced Logistic Regresssion graph overall accuracy for max iters
#------------------------------------------------------------------------------------------
plot_df = lr_df[[
    "Max_iters", 
    "Accuracy", 
    "Macro Avg F1-Score", 
    "Weighted Avg F1-Score"
]].copy()

plot_df_melted = plot_df.melt(
    id_vars=["Max_iters"], 
    value_vars=["Accuracy", "Macro Avg F1-Score", "Weighted Avg F1-Score"],
    var_name="Metric",
    value_name="F1-Score"
)

plt.figure(figsize=(8,6))
sns.barplot(data=plot_df_melted, x="Max_iters", y="F1-Score", hue="Metric")
plt.title("Balanced Logistic Regression Performance Vs Max interations")
plt.xlabel("Max interations")
plt.ylim(0,1)
plt.legend(title="Metric")
plt.tight_layout()
plt.savefig(out_dir + "\Logistic Regression Balanced Max interations")
plt.show()
#------------------------------------------------------------------------------------------

#Balanced vs unbalanced Random Forest graph accuracy
#------------------------------------------------------------------------------------------
rf_df = model_comparisons[model_comparisons["Model"] == "Random Forest"]

plot_df = rf_df[[
    "Class_weight", 
    "Accuracy", 
    "Macro Avg F1-Score", 
    "Weighted Avg F1-Score"
]].copy()

plot_df_melted = plot_df.melt(id_vars="Class_weight",
                              var_name="Metric",
                              value_name="F1-Score")

plt.figure(figsize=(8,6))
sns.barplot(data=plot_df_melted, x="Metric", y="F1-Score", hue="Class_weight")
plt.title("Random Forest Overall F-1 Scores: Balanced Vs Unbalanced")
plt.ylim(0, 1)
plt.legend(title="Class Weight")
plt.tight_layout()
plt.savefig(out_dir + "\Random Forest Balanced Vs Unbalanced overall")
plt.show()
#------------------------------------------------------------------------------------------

#Balanced vs unbalanced Random Forest graph per class
#------------------------------------------------------------------------------------------
plot_df = rf_df[[
    "Class_weight", 
    "60%-69% F1-Score", 
    "70%-79% F1-Score", 
    "80%+ F1-Score"
]].copy()

plot_df_melted = plot_df.melt(
    id_vars="Class_weight", 
    var_name="Target Class", 
    value_name="F1-Score"
)


# Plot grouped bar chart
plt.figure(figsize=(8,6))
sns.barplot(data=plot_df_melted, x="Target Class", y="F1-Score", hue="Class_weight")
plt.title("Random Forest F1-Score Per Class: Balanced Vs Unbalanced")
plt.ylim(0,1)
plt.legend(title="Class Weight")
plt.tight_layout()
plt.savefig(out_dir + "\Random Forest Balanced Vs Unbalanced per class")
plt.show()
#------------------------------------------------------------------------------------------

#Balanced Random Forest graph overall accuracy for n_estimators
#------------------------------------------------------------------------------------------
rf_balanced_df = rf_df[
    (rf_df["Class_weight"] == "Balanced")
].copy()

plot_df = rf_balanced_df[[
    "Estimators", 
    "Accuracy", 
    "Macro Avg F1-Score", 
    "Weighted Avg F1-Score"
]].copy()

plot_df_melted = plot_df.melt(
    id_vars=["Estimators"], 
    value_vars=["Accuracy", "Macro Avg F1-Score", "Weighted Avg F1-Score"],
    var_name="Metric",
    value_name="F1-Score"
)

plt.figure(figsize=(8,6))
sns.barplot(data=plot_df_melted, x="Estimators", y="F1-Score", hue="Metric")
plt.title("Balanced Logistic Regression Performance Vs Number Of Estimators")
plt.xlabel("Number Of Estimators")
plt.ylim(0,1)
plt.legend(title="Metric")
plt.tight_layout()
plt.savefig(out_dir + "\Random Forest Balanced Number Of Estimators")
plt.show()
#------------------------------------------------------------------------------------------

#Balanced Random Forest graph overall accuracy for max depth
#------------------------------------------------------------------------------------------
plot_df = rf_df[[
    "Max_depth", 
    "Accuracy", 
    "Macro Avg F1-Score", 
    "Weighted Avg F1-Score"
]].copy()

plot_df["Max_depth"] = plot_df["Max_depth"].astype(str)

plot_df_melted = plot_df.melt(
    id_vars=["Max_depth"], 
    value_vars=["Accuracy", "Macro Avg F1-Score", "Weighted Avg F1-Score"],
    var_name="Metric",
    value_name="F1-Score"
)

plt.figure(figsize=(8,6))
sns.barplot(data=plot_df_melted, x="Max_depth", y="F1-Score", hue="Metric")
plt.title("Balanced Random Forest Performance Vs Max Depth")
plt.xlabel("Max Depth")
plt.ylim(0,1)
plt.legend(title="Metric")
plt.tight_layout()
plt.savefig(out_dir + "\Random Forest Balanced Max Depth")
plt.show()
#------------------------------------------------------------------------------------------

#Balanced Random Forest graph overall accuracy for max depth
#------------------------------------------------------------------------------------------
plot_df = rf_df[[
    "Min_sample_leaf", 
    "Accuracy", 
    "Macro Avg F1-Score", 
    "Weighted Avg F1-Score"
]].copy()

plot_df_melted = plot_df.melt(
    id_vars=["Min_sample_leaf"], 
    value_vars=["Accuracy", "Macro Avg F1-Score", "Weighted Avg F1-Score"],
    var_name="Metric",
    value_name="F1-Score"
)

plt.figure(figsize=(8,6))
sns.barplot(data=plot_df_melted, x="Min_sample_leaf", y="F1-Score", hue="Metric")
plt.title("Balanced Random Forest Performance Vs Minimuim Sample Leafs")
plt.xlabel("Minimuim Sample Leafs")
plt.ylim(0,1)
plt.legend(title="Metric")
plt.tight_layout()
plt.savefig(out_dir + "\Random Forest Balanced Min Sample leafs")
plt.show()
#------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------

#Use 'best' model hyperparameters for final graphs and classification reports
#------------------------------------------------------------------------------------------
#Txt files for classification rs of best model
#------------------------------------------------------------------------------------------
pipe_logreg = Pipeline(steps=[
    ("prep", preprocess),
    ("model", LogisticRegression(max_iter=100,
                                 C=0.001,
                                 class_weight='balanced'))
])
pipe_logreg.fit(X_train, y_train)
pred_lr = pipe_logreg.predict(X_test)

pipe_rf = Pipeline(steps=[
    ("prep", preprocess),
    ("model", RandomForestClassifier(n_estimators=100,
                                     random_state=42,
                                     n_jobs=-1, class_weight= 'balanced',
                                     max_depth=None,
                                     min_samples_leaf= 4))
])
pipe_rf.fit(X_train, y_train)
pred_rf = pipe_rf.predict(X_test)

with open(os.path.join(out_dir, "classification_r_logreg.txt"), "w") as f:
    f.write(classification_report(y_test, pred_lr, zero_division=0))
with open(os.path.join(out_dir, "classification_r_rf.txt"), "w") as f:
    f.write(classification_report(y_test, pred_rf, zero_division=0))
#------------------------------------------------------------------------------------------

#Feature imporortance for Random Forest
#------------------------------------------------------------------------------------------
numeric_features = numeric_cols
prep = pipe_rf.named_steps['prep']
trans = prep.transformers_[1][1]
encoder = trans.named_steps['encoder']
cat_features = encoder.get_feature_names_out(categorical_cols)

all_features = np.concatenate([numeric_features, cat_features])

importances = pipe_rf.named_steps['model'].feature_importances_
feature_importances = pd.Series(importances, index=all_features).sort_values(ascending=False)

top = feature_importances.head(10)[::-1]
labels = [textwrap.fill(label, 50) for label in top.index] 

plt.figure(figsize=(14, 10))
plt.barh(range(len(top)), top.values)
plt.yticks(range(len(top)), labels, fontsize=11)
plt.xlabel("Feature Importance")
plt.title("Top 10 Feature Importances For Random Forest")
plt.tight_layout()
plt.savefig(out_dir + "\Random Forest Feature Importance")
plt.show()
#------------------------------------------------------------------------------------------

#Confusion Matrixs
#------------------------------------------------------------------------------------------
#Defs taken from deliverable 4

def save_fig(fig, path, dpi=200):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    
def plot_cm(cm, classes, title, out_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(cm)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_yticklabels(classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.subplots_adjust(left=0.22, bottom=0.25, right=0.98, top=0.90)
    save_fig(fig, out_path)
    


classes = sorted(pd.unique(y_test))
cm_lr = confusion_matrix(y_test, pred_lr, labels=classes)
cm_rf = confusion_matrix(y_test, pred_rf, labels=classes)
plot_cm(cm_lr, classes, "Confusion Matrix – Logistic Regression", os.path.join(out_dir, "confusion_matrix_logreg.png"))
plot_cm(cm_rf, classes, "Confusion Matrix – Random Forest", os.path.join(out_dir, "confusion_matrix_rf.png"))
#------------------------------------------------------------------------------------------

#Model interprebaility Log Reg 
#------------------------------------------------------------------------------------------
log_reg = pipe_logreg.named_steps['model']
prep_lr = pipe_logreg.named_steps['prep']
encoder_lr = prep_lr.transformers_[1][1].named_steps['encoder']
cat_features_lr = encoder_lr.get_feature_names_out(categorical_cols)
all_features_lr = np.concatenate([numeric_cols, cat_features_lr])

co = pd.Series(log_reg.coef_[0], index=all_features_lr).sort_values()
co_t = co.tail(10)
co_b = co.head(10)

comb = pd.concat([co_b, co_t])

labels = [textwrap.fill(label, 60) for label in comb.index]

plt.figure(figsize=(14, 10))
plt.barh(labels, comb.values, color=['red']*len(co_b) + ['green']*len(co_t))
plt.title("Logistic Regression Feature Coefficients")
plt.yticks(range(len(comb)), labels, fontsize=10)
plt.xlabel("Coefficient Values")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "Logestic Regresssion Feature Importances.png"))
plt.show()
#------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------



















