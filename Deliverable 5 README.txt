1. Replication of models and graphs in python:
Step 1:
Within the python script set excel_path to the file path pointing to the clean_dataset_model_ready.xlsx file that was generated in deliverable 4.
Step 2:
Set out_dir to a directory where you would like to store the results of the script.
Step 3:
The script can now be run in full (or in sections through an IDE alternatively) which will output: 
•	Full_model_comparisons.csv, contains all the classification reports for all the different models generated with the different hyperparameters combinations.
•	Graphs used to determine best hyperparameters for the models (classification reports, confusion matrices, and hyperparameter average performance graphs).
•	Feature importance graphs.
2. Version control
•	Python: 3.13
•	pandas: 2.2.3
•	numpy: 2.1.3
•	matplotlib: 3.10.0
•	scikit-learn: 1.6.1
•	seaborn: 0.13.2
3. Fixed seeds:
Train_test_spli, random_state = 42.
Random Forest Classifier: random_state = 42.
4. Hyperparameters used:
Logistic Regression and Random Forest Classifier:
•	Class weight
Logistic regression:
•	Max iterations
•	C value
Random Forest Classifier:
•	Estimators
•	Max depth
•	Minimum sample leaf
