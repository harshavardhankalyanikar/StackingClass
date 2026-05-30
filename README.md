# 🏥 Stacking Classification: Diabetes Prediction

A comprehensive machine learning project implementing **Stacking Ensemble Classification** with hyperparameter tuning to predict diabetes in patients based on various medical measurements.

## 📋 Project Overview

This project uses the **Pima Indian Diabetes Dataset** to build a classification model that predicts whether a patient has diabetes (binary classification: 0 or 1).

**Key Features:**
- ✅ **Stacking Ensemble** combining multiple base learners for superior accuracy
- ✅ Implemented **GridSearchCV** for hyperparameter tuning across all base learners and meta-learner
- ✅ Comprehensive data cleaning and EDA
- ✅ Multiple evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- ✅ Base learner contribution analysis and comparison chart
- ✅ Interactive Streamlit web application for real-time predictions

## 📁 Project Structure

```
StackingClass/
├── notebooks/
│   └── diabetes_stacking_classification.ipynb   # Main analysis notebook
├── data/
│   └── diabetes.csv                              # Dataset (768 samples, 9 features)
├── models/
│   ├── stacking_classifier.pkl                  # Trained Stacking classifier model
│   ├── scaler.pkl                               # Feature scaler
│   ├── feature_names.pkl                        # Feature column names
│   └── hyperparameters.pkl                      # Best hyperparameters & metrics
├── app.py                                        # Streamlit web application
├── style.css                                     # Custom styling
├── requirements.txt                              # Python dependencies
└── README.md                                     # This file
```

## 🔬 Dataset Information

**File:** `data/diabetes.csv`

**Features (8):**
1. **Pregnancies** – Number of pregnancies
2. **Glucose** – Plasma glucose concentration (mg/dL)
3. **BloodPressure** – Diastolic blood pressure (mmHg)
4. **SkinThickness** – Triceps skin fold thickness (mm)
5. **Insulin** – 2-Hour serum insulin (mu U/ml)
6. **BMI** – Body Mass Index (kg/m²)
7. **DiabetesPedigreeFunction** – Diabetes pedigree function
8. **Age** – Age in years

**Target:** `Outcome` (0 = No Diabetes, 1 = Diabetes)

**Statistics:**
- Total Samples: 768
- Positive Cases (Diabetes): ~35%
- Negative Cases (No Diabetes): ~65%

## 🚀 Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook

```bash
jupyter notebook notebooks/diabetes_stacking_classification.ipynb
```

The notebook will:
- Load and explore the diabetes dataset
- Perform data cleaning and EDA
- Build a Stacking Classifier with 4 base learners + meta-learner
- Tune all estimator hyperparameters with GridSearchCV
- Evaluate the model with multiple metrics
- Compare base learner vs stacking ensemble accuracy
- Save trained model and artifacts

### 3. Run the Streamlit Application

```bash
streamlit run app.py
```

The web app provides:
- 📊 Dataset preview and statistics
- 🧩 Stacking ensemble architecture overview
- ⚙️ Optimized hyperparameter display (grouped by estimator)
- 📈 Model performance metrics
- 🎯 Confusion matrix visualization
- 📊 ROC curve analysis
- 🔬 Base learner vs ensemble accuracy comparison
- 🔮 Real-time diabetes risk prediction

## 🔍 Model Details

### Algorithm: Stacking Ensemble Classification

Stacking (stacked generalization) trains multiple **base learners** on the same dataset, then uses a **meta-learner** to combine their predictions optimally.

```
Input Features
      │
      ├──▶ Random Forest      ─┐
      ├──▶ Gradient Boosting  ─┤ predict_proba
      ├──▶ SVM                ─┤ (5-fold CV)
      └──▶ KNN                ─┘
                                │
                          Meta-features
                                │
                         Logistic Regression  (meta-learner)
                                │
                          Final Prediction
```

**Base Learners:**

| Estimator | Role |
|-----------|------|
| 🌲 `RandomForestClassifier` | Captures non-linear interactions via ensemble of trees |
| 📈 `GradientBoostingClassifier` | Sequential boosting for high accuracy |
| 🔷 `SVC (probability=True)` | Strong boundary learner in scaled feature space |
| 🔵 `KNeighborsClassifier` | Distance-based complementary learner |

**Meta-Learner:** `LogisticRegression` – learns how to best combine base learner outputs

### Hyperparameter Tuning (GridSearchCV)

All base estimators and the meta-learner are tuned jointly using sklearn's `estimator__param` prefix convention:

| Parameter | Values Tested |
|-----------|---------------|
| `rf__n_estimators` | [100, 200] |
| `rf__max_depth` | [None, 5, 10] |
| `gb__n_estimators` | [100, 150] |
| `gb__learning_rate` | [0.05, 0.1] |
| `svm__C` | [0.1, 1, 10] |
| `knn__n_neighbors` | [5, 9] |
| `final_estimator__C` | [0.01, 0.1, 1] |

**CV Strategy:** 3-fold cross-validation (increase to 5 for more robust tuning)

**Stack Method:** `predict_proba` – passes class probability outputs to the meta-learner

### Data Preprocessing

1. **Data Cleaning:**
   - Remove duplicate rows
   - Replace physiologically impossible zero values with column medians (Glucose, BloodPressure, SkinThickness, Insulin, BMI)

2. **Feature Scaling:**
   - StandardScaler normalization (mean = 0, std = 1)
   - Fitted on training data only; applied to test data

3. **Train-Test Split:**
   - 80% training, 20% testing
   - Stratified split to maintain class balance

## 📊 Model Performance Metrics

After hyperparameter tuning:

| Metric | Value |
|--------|-------|
| **Training Accuracy** | ~0.86 |
| **Testing Accuracy** | ~0.80 |
| **Precision** | ~0.75 |
| **Recall** | ~0.68 |
| **F1 Score** | ~0.71 |
| **ROC-AUC** | ~0.85 |

*Note: Actual values depend on GridSearchCV results and random seed.*

## 📈 Exploratory Data Analysis (EDA)

The notebook includes:
- ✅ Target variable distribution (count & percentage)
- ✅ Feature distributions by outcome (diabetes vs no diabetes)
- ✅ Correlation matrix heatmap
- ✅ Box plots and histograms

## 🎯 Classification Metrics Explained

- **Accuracy** – Overall correctness of predictions
- **Precision** – Of predicted positive cases, how many were correct
- **Recall** – Of actual positive cases, how many were correctly predicted
- **F1 Score** – Harmonic mean of precision and recall
- **ROC-AUC** – Model's ability to distinguish between classes

## 🔮 Making Predictions

### Using the Streamlit App:
1. Open the app: `streamlit run app.py`
2. Enter patient measurements in the prediction section
3. Click **🏥 Predict Diabetes Risk**
4. Get instant prediction with confidence score from the stacking ensemble

### Using Python Code:

```python
import joblib
import numpy as np

# Load model and scaler
model  = joblib.load('models/stacking_classifier.pkl')
scaler = joblib.load('models/scaler.pkl')

# Prepare input (example values)
input_data = np.array([[6, 148, 72, 35, 0, 33.6, 0.627, 50]])

# Scale features
input_scaled = scaler.transform(input_data)

# Make prediction
prediction    = model.predict(input_scaled)[0]
probabilities = model.predict_proba(input_scaled)[0]

print(f"Prediction: {prediction}")  # 0 or 1
print(f"No Diabetes: {probabilities[0]:.2%}  |  Diabetes: {probabilities[1]:.2%}")
```

## 📝 Files Generated After Running Notebook

After executing the notebook, the following files are created in the `models/` directory:

1. **stacking_classifier.pkl** – Trained Stacking ensemble model
2. **scaler.pkl** – StandardScaler for feature normalization
3. **feature_names.pkl** – List of feature column names
4. **hyperparameters.pkl** – Best hyperparameters, base learner scores, and performance metrics

## 🔧 Technologies Used

- **Python 3.11+**
- **scikit-learn** – StackingClassifier, RandomForest, GradientBoosting, SVM, KNN, LogisticRegression
- **pandas** – Data manipulation and analysis
- **numpy** – Numerical computing
- **matplotlib & seaborn** – Data visualization
- **streamlit** – Web application framework
- **joblib** – Model serialization

## 📚 Key References

- [scikit-learn StackingClassifier Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)
- [GridSearchCV Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
- [Pima Indian Diabetes Dataset](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)

## 💡 Future Enhancements

- [ ] Add SHAP values for model interpretability across base learners
- [ ] Try alternative meta-learners (XGBoost, Neural Network)
- [ ] Address class imbalance with SMOTE or class weights
- [ ] Cross-validation for more robust evaluation
- [ ] Deployment on cloud platforms (AWS, Azure, Google Cloud)
- [ ] REST API endpoint for predictions

## ⚠️ Important Notes

1. **Medical Disclaimer:** This model is for educational purposes and should NOT be used as a medical diagnosis tool
2. **Data Privacy:** Handle patient data responsibly and ensure HIPAA/GDPR compliance
3. **Training Time:** GridSearchCV over a stacking ensemble is computationally intensive; reduce `cv` or grid size for faster iteration
4. **Imbalanced Data:** Dataset has class imbalance (~35% positive); consider SMOTE or class weights for production use

## 🤝 Contributing

Feel free to:
- Report issues
- Suggest improvements
- Submit pull requests
- Share feedback

## 📄 License

This project is open source and available for educational and research purposes.

---

**Last Updated:** May 2026  
**Version:** 2.0  
**Status:** Complete ✅
