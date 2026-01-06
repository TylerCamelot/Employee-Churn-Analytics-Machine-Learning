# Employee Churn Analytics & Machine Learning

## Overview
This team-based machine learning project analyzes employee churn at **Dunder Mifflin** with the goal of identifying at-risk employees and uncovering the key drivers of turnover. Using supervised classification models, we translate predictive insights into actionable, data-driven retention strategies.

## Business Problem
Employee churn creates significant financial and operational challenges, including increased hiring costs, productivity loss, and branch-level disruption. Dunder Mifflin lacked a proactive, data-driven approach to identifying employees at high risk of leaving, relying instead on reactive responses after resignations occurred.

## Data
- ~1,500 employee records across multiple Dunder Mifflin branches  
- Public, synthetic HR dataset used for academic analysis  
- Target variable: **ChurnLikelihood** (High, Moderate, Low)  
- Feature groups include:
  - Job & environment satisfaction
  - Performance and training metrics
  - Compensation and workload indicators
  - Tenure and branch location

## Modeling Approach
- Built and evaluated multiple supervised classification models:
  - Logistic Regression
  - Naïve Bayes
  - Decision Tree
  - Random Forest
- Applied preprocessing techniques including:
  - Outlier capping (IQR-based)
  - Dummy variable encoding
  - Class imbalance handling (class weights, SMOTE)
  - Hyperparameter tuning with GridSearchCV
- Used **10-fold cross-validation** for robust model evaluation

### Custom Scoring Metric
To reflect real business costs, models were compared using a weighted composite score:
- **Recall (60%)** – prioritize identifying at-risk employees  
- **AUC (25%)** – measure class separability  
- **Precision (15%)** – limit unnecessary retention actions  

## Results
| Model | Accuracy | Recall | AUC | Scoring Metric |
|------|--------|------|-----|----------------|
| Naïve Bayes (SMOTE) | 0.948 | 0.907 | 0.983 | **0.922** |
| Logistic Regression (Balanced) | 0.969 | 0.908 | 0.987 | 0.919 |
| Decision Tree (SMOTE + Tuned) | 0.935 | 0.895 | 0.926 | **0.905** |
| Random Forest (Grid Search) | 0.948 | 0.856 | 0.981 | 0.898 |

The strongest predictive performance came from **Naïve Bayes with SMOTE**, while **Logistic Regression** provided the clearest interpretability for business decision-making.

## Key Insights
- **Environment Satisfaction** was the most influential predictor of churn, accounting for over 80% of model decision influence
- **Job Satisfaction** and **Tenure** strongly impacted churn likelihood
- **Branch-level effects** were significant, with Miami and Denver exhibiting elevated churn
- Workload indicators (projects and overtime) increased churn risk

## Business Recommendations
- Invest in workplace culture and leadership development initiatives
- Expand employee support systems and well-being resources
- Strengthen career development and internal mobility pathways
- Implement **site-specific retention strategies** for high-risk branches
- Use predicted churn scores to prioritize proactive HR interventions

## Limitations
- Synthetic dataset limits real-world generalizability
- Class imbalance, particularly the small low-churn group
- Snapshot (non-longitudinal) data limits temporal churn analysis

## Tech Stack
Python · pandas · NumPy · scikit-learn · matplotlib · seaborn

## My Contributions
- Developed the full machine learning pipeline in Python, from preprocessing through model evaluation
- Implemented and compared all supervised classification models
- Led the Naïve Bayes modeling, optimization, and write-up

## Contributors
- Tyler Camelot  
- Ziqi Huang  
- Yu-Fang Huang  
- Ilnaz Bagheri  
- Lasya Reddy Kotha
