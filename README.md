# 💳 Credit Card Default Prediction Using ANN

An end-to-end Deep Learning project that predicts whether a credit card customer is likely to default on their payment in the following month using an Artificial Neural Network (ANN).

The project covers exploratory data analysis, preprocessing, neural network development, hyperparameter optimization, model evaluation and Streamlit application development.

## 📌 Problem Statement

Credit card defaults can result in significant financial losses for financial institutions. Identifying customers who may default can support credit risk assessment and proactive risk management.

## 🎯 Objectives

- Analyze customer demographics and financial behaviour.
- Identify patterns associated with credit card defaults.
- Build a binary classification model using ANN.
- Optimize hyperparameters using Optuna.
- Evaluate model performance using classification metrics.
- Develop an interactive Streamlit application.

## 📊 Dataset Information

| Attribute | Details |
|---|---|
| Total Records | 30,000 |
| Original Columns | 25 |
| Independent Features | 23 |
| Features After Encoding | 31 |
| Target Variable | default |
| Problem Type | Binary Classification |
| Non-Default Customers | 77.88% |
| Default Customers | 22.12% |

### Input Features

- Credit Limit
- Age
- Gender
- Education
- Marital Status
- Repayment History
- Previous Bill Amounts
- Previous Payment Amounts

### Target Variable

- 0 — No Default
- 1 — Default

## 🛠️ Technology Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow
- Keras
- Optuna
- Pickle
- Streamlit
- Git and GitHub

## 🔍 Exploratory Data Analysis

- Missing value analysis
- Duplicate record identification
- Statistical analysis
- Univariate analysis
- Bivariate analysis
- Multivariate analysis
- Outlier detection
- Correlation analysis
- Target distribution analysis

## ⚙️ Data Preprocessing

- Removed irrelevant ID column.
- Handled inconsistent categorical values.
- Applied Label Encoding to the target variable.
- Applied One-Hot Encoding to categorical features.
- Standardized numerical features using StandardScaler.
- Implemented Pipeline and ColumnTransformer.
- Used stratified training, validation and testing splits.

### Dataset Splitting

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 19,200 | 64% |
| Validation | 4,800 | 16% |
| Testing | 6,000 | 20% |

## 🧠 ANN Architecture

| Layer | Neurons | Activation |
|---|---:|---|
| Input Layer | 31 | - |
| Hidden Layer 1 | 32 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Hidden Layer 3 | 64 | ReLU |
| Hidden Layer 4 | 64 | ReLU |
| Output Layer | 1 | Sigmoid |

Dropout of 10% is applied after each hidden layer.

## 🔧 Hyperparameter Optimization

Optuna was used to perform 30 trials and identify a suitable combination of hyperparameters by maximizing validation recall.

### Selected Hyperparameters

| Hyperparameter | Value |
|---|---|
| Best Trial | 15 |
| Hidden Layers | 4 |
| Activation Function | ReLU |
| Optimizer | RMSprop |
| Loss Function | Binary Crossentropy |
| Dropout Rate | 0.1 |
| Batch Size | 32 |
| Maximum Epochs | 100 |
| Classification Threshold | 0.5 |

### Callbacks

- EarlyStopping — Stops training when validation loss stops improving.
- ModelCheckpoint — Saves the model with the lowest validation loss during each trial.

## 📈 Model Performance

### Training and Testing Performance

| Metric | Training | Testing |
|---|---:|---:|
| Accuracy | 82.74% | 81.65% |
| Loss | 0.4210 | 0.4359 |

### Classification Metrics

| Metric | Test Score |
|---|---:|
| Accuracy | 81.65% |
| Precision | 64.09% |
| Recall | 38.73% |
| F1-Score | 48.29% |

### Confusion Matrix

| Actual / Predicted | No Default | Default |
|---|---:|---:|
| No Default | 4385 | 288 |
| Default | 813 | 514 |

## 💡 Key Observations

- The ANN achieved a testing accuracy of 81.65%.
- Training and testing accuracy differed by approximately 1.09 percentage points.
- The model correctly identified 514 out of 1,327 actual defaulters.
- Class imbalance remains a challenge for identifying default customers.
- Improving minority-class recall is an area for further experimentation.

## 🌐 Streamlit Application

The application allows users to:

- Enter customer demographic information.
- Provide six months of repayment history.
- Enter previous bill and payment amounts.
- Generate credit card default predictions.
- View the model's default score.
- Reset input values.

## 📁 Project Structure

```text
Credit-Card-Default-Prediction-ANN/
│
├── credit_app.py
├── ann_model.keras
├── preprocessor.pkl
├── feature_names.pkl
├── requirements.txt
└── README.md
```

## 🚀 Run the Application Locally

Python 3.12 is recommended for the provided dependencies.

### 1. Clone the repository

```bash
git clone https://github.com/Murali-19-hub/Credit-Card-Default-Prediction-ANN.git
```

### 2. Navigate to the project directory

```bash
cd Credit-Card-Default-Prediction-ANN
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run Streamlit

```bash
python -m streamlit run credit_app.py
```

## 🔮 Future Improvements

- Classification threshold optimization
- Class weight experimentation
- Further resampling experiments
- Model explainability using SHAP
- Probability calibration
- Comparison with traditional machine learning algorithms

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes. The model has limited recall and has not been validated for real-world lending decisions. Use fictional customer information when testing the application.

## 👨‍💻 Author

**Peddireddy Murali Krishna Reddy**

Data Science Enthusiast | Machine Learning | Deep Learning

- [LinkedIn](https://www.linkedin.com/in/peddireddy-murali-krishna-reddy-29ab5b353/)
- [GitHub](https://github.com/Murali-19-hub)

## 🙏 Acknowledgements

Developed as part of the Artificial Neural Network hands-on project at Innomatics Research Labs.
