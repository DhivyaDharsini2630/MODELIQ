
# MODELIQ – ML Model Reliability & Explainability Workbench

An interactive machine learning platform built with Python and Streamlit to train, evaluate, compare, and interpret machine learning models.

## About the Project

MODELIQ is an end-to-end machine learning workbench designed to make model evaluation and explainability more accessible.

It provides an interactive dashboard where users can upload datasets, train machine learning models, evaluate their performance, explore feature importance, and understand predictions using SHAP.

## Key Features

- **Dataset Explorer:** Upload CSV datasets and inspect data quality, structure, and missing values.
- **Model Training:** Train and compare Logistic Regression, Decision Tree, and Random Forest models.
- **Performance Evaluation:** Evaluate models using Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
- **Explainable AI:** Explore feature importance and SHAP-based explanations.
- **Prediction Lab:** Generate predictions using trained models and visualize prediction probabilities.
- **Reports:** Export model evaluation results for further analysis.
- **Interactive Dashboard:** Navigate all features through a modern Streamlit interface.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive dashboard |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Plotly | Interactive visualizations |
| SHAP | Model explainability |
| Matplotlib | Data visualization |

## Project Structure

```text
MODELIQ/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── modules/
├── assets/
├── sample_data/
└── reports/
```

*The folders shown above are part of the suggested structure; adjust them to match the actual files in your repository.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/MODELIQ.git
```

### 2. Navigate to the project folder

```bash
cd MODELIQ
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Machine Learning Models

MODELIQ currently supports:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Model Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Explainability

MODELIQ integrates SHAP (SHapley Additive exPlanations) to explore how individual features contribute to model outputs.

These explanations describe model behaviour and should not be interpreted as proof of causation.

## Future Enhancements

- Additional machine learning algorithms
- Advanced model reliability analysis
- More explainability visualizations
- Enhanced report generation
- Model monitoring capabilities

## Author

**M. L. Dhivya Dharsini**

BE – Computer Science and Engineering  
Specialization: Artificial Intelligence and Machine Learning

---

⭐ If you find this project interesting, consider starring the repository!
