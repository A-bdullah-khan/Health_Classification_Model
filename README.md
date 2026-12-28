# NovaGen Health Classification Model

A Machine Learning classification model that predicts whether an individual is classified as **Healthy** or **Unhealthy** based on the information provided in the dataset.

The project uses a **Random Forest Classifier** from Scikit-Learn to learn patterns from individual health-related data and perform binary classification. It includes dataset loading, feature-target separation, stratified train/test splitting, model training, and accuracy-based evaluation.

The model is trained using 200 decision trees to improve classification performance and provide predictions based on the input features.

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-Learn |
| Model | Random Forest Classifier |
| Data Splitting | train_test_split |
| Evaluation | Accuracy Score |

## Pipeline

1. **Dataset Loading:** Loads `novagen_dataset.csv` using Pandas.
2. **Feature and Target Separation:** Separates the independent features (`X`) from the target variable (`Target`).
3. **Train/Test Split:** Splits the dataset into 80% training data and 20% testing data.
4. **Stratified Sampling:** Uses `stratify=y` to maintain the original target-class distribution in both training and testing datasets.
5. **Model Configuration:** Initializes a Random Forest Classifier with 200 estimators, unlimited maximum depth, and `random_state=42`.
6. **Model Training:** Trains the classifier using the training dataset.
7. **Prediction:** Generates predictions on the unseen testing dataset.
8. **Model Evaluation:** Evaluates classification performance using Accuracy Score.

## Model

**Random Forest Classifier**

Random Forest is an ensemble Machine Learning algorithm that combines multiple decision trees to make predictions.

In this project, the classifier uses 200 decision trees. Each tree contributes to the final classification through majority voting.

The model is configured with:

| Hyperparameter | Value |
|---|---|
| n_estimators | 200 |
| max_depth | None |
| random_state | 42 |

## Model Evaluation

The model uses Accuracy Score to measure the percentage of correctly classified samples in the testing dataset.

\[
Accuracy = \frac{Correct\ Predictions}{Total\ Predictions}
\]

**Evaluation Metric:**

| Metric | Purpose |
|---|---|
| Accuracy | Measures the proportion of correct predictions across the test dataset. |

**Note:** Actual accuracy results should be added after running the model on the dataset.

## Project Structure

```text
NovaGen_Health_Classification_Model/
│
├── novagen_dataset.csv       # Health-related dataset
├── main.py                   # Data loading, model training & evaluation
├── requirements.txt          # Project dependencies
├── README.md                 # Project documentation
└── .gitignore                # Files excluded from Git tracking
```

## Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd NovaGen_Health_Classification_Model
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```powershell
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Dataset

The project uses `novagen_dataset.csv` as its input dataset.

The dataset must contain:

- Health-related input features used for classification.
- A `Target` column representing the classification labels.

The `Target` column is separated from the remaining features during preprocessing.

Place the dataset in the root project directory.

## Usage

Run the following command to train and evaluate the model:

```bash
python main.py
```

The script trains the Random Forest classifier and displays its accuracy on the test dataset.

### Example Output

```text
Accuracy: [Actual Score]
```

*The actual score depends on the dataset and should be added after executing the model.*

## Requirements

The project dependencies are:

```text
numpy
pandas
scikit-learn
```

## Future Improvements

- Add Precision, Recall, F1 Score, and Confusion Matrix for more comprehensive evaluation.
- Save the trained model using Joblib.
- Implement predictions for new individual records.
- Perform hyperparameter tuning to optimize model performance.
- Analyze feature importance to understand which input variables influence predictions.
- Apply cross-validation for more reliable performance evaluation.

## Important Note

This model is an educational Machine Learning classification project. Its predictions should not be treated as medical diagnoses or used as a substitute for professional medical assessment.

## Author

**Abdullah Haroon Khan**
