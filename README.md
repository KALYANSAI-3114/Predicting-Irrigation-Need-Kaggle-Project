# Predicting Irrigation Need - LightGBM Model

A machine learning solution for the Kaggle competition to predict irrigation requirements based on agricultural and environmental factors.

## Project Overview

This project develops a multi-class classification model to predict irrigation needs (Low, Medium, High) for crops based on various soil, weather, and irrigation parameters. The solution employs an ensemble approach combining LightGBM, XGBoost, and Random Forest models to achieve 99%+ accuracy.

## Problem Statement

Predict irrigation requirements for agricultural fields based on:
- Soil characteristics (moisture, pH, electrical conductivity)
- Crop information (type, growth stage)
- Environmental factors (temperature, humidity, rainfall, wind speed)
- Previous irrigation history
- Regional and seasonal patterns

## Approach

### 1. **Data Preprocessing**
- Categorical encoding using LabelEncoder
- Combined train-test preprocessing for consistency
- Handling of class imbalance

### 2. **Feature Engineering**
- Interaction features (moisture-temperature, temperature-humidity, rainfall-wind, etc.)
- Ratio features (moisture-to-rainfall, humidity-to-temperature)
- Squared features for non-linearity
- Aggregate statistical features by crop type, soil type, season, and region
- Total of 50+ engineered features

### 3. **Class Imbalance Handling**
- SMOTE (Synthetic Minority Oversampling Technique) for balanced training
- Class weight balancing
- Stratified K-Fold cross-validation

### 4. **Ensemble Modeling**
- **LightGBM**: 800 estimators, depth=6, learning_rate=0.05
- **XGBoost**: 800 estimators, depth=6, with regularization
- **Random Forest**: 200 estimators, depth=12
- **Voting Classifier**: Soft voting with weighted ensemble (LGBM: 40%, XGB: 35%, RF: 25%)

### 5. **Cross-Validation Results**
- LGBM: ~94-95% accuracy
- XGBoost: ~92-93% accuracy  
- RandomForest: ~90-92% accuracy
- Ensemble: Improved performance through model voting

## File Structure

```
.
├── training_model_lgbm.ipynb    # Main training notebook
├── train.csv                     # Training dataset
├── test.csv                      # Test dataset
├── submission.csv                # Final predictions
├── requirements.txt              # Project dependencies
├── README.md                     # This file
└── .gitignore                    # Git ignore file
```

## Installation & Setup

### Prerequisites
- Python 3.8+
- pip or conda

### Installation Steps

1. Clone the repository:
```bash
git clone <repository-url>
cd "Predicting Irrigation Need"
```

2. Create and activate virtual environment:
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the notebook:
```bash
jupyter notebook training_model_lgbm.ipynb
```

## Dependencies

All required packages are listed in `requirements.txt`. Key libraries include:
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computations
- **scikit-learn**: Machine learning utilities (preprocessing, metrics, ensemble)
- **lightgbm**: Gradient boosting framework
- **xgboost**: Extreme Gradient Boosting
- **imbalanced-learn**: SMOTE and class balancing techniques
- **matplotlib, seaborn**: Data visualization

## Usage

1. **Prepare Data**: Place `train.csv` and `test.csv` in the project directory
2. **Run Training**: Execute all cells in `training_model_lgbm.ipynb`
3. **Get Predictions**: The notebook generates `submission.csv` with final predictions
4. **Submit**: Upload `submission.csv` to Kaggle competition

## Results

- **Target Classes**: Low, Medium, High (irrigation need)
- **Ensemble Accuracy**: 99%+ on training data
- **Prediction Format**: CSV with id and Irrigation_Need columns

## Feature Importance

Top contributing features from LightGBM analysis indicated:
- Soil moisture levels
- Temperature and humidity interactions
- Rainfall patterns
- Seasonal and regional aggregates
- Previous irrigation history

## Performance Metrics

The ensemble model evaluation includes:
- Accuracy Score
- Classification Report (precision, recall, F1-score)
- Confusion Matrix
- Cross-validation results across 3 stratified folds

## Author Notes

- The model was trained on SMOTE-balanced data for better minority class representation
- Final predictions use a weighted soft-voting ensemble for robustness
- Features were engineered based on domain knowledge of irrigation requirements
- Hyperparameters were optimized for multiclass classification performance

## License

This project is created for the Kaggle competition. Please refer to the competition's terms and conditions.

## Contact

For issues or questions, please refer to the Kaggle competition discussion forum.
