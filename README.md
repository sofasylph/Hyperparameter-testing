# ML Hyperparameter Sensitivity Analysis

A comprehensive study analyzing how machine learning model performance varies across different hyperparameter values using multiple datasets and cross-validation strategies.

## Overview

This project evaluates hyperparameter sensitivity for 6 machine learning models across 6 datasets:

**Models:**
- Logistic Regression (LR) - C parameter
- Random Forest (RF) - max_depth parameter
- Support Vector Machine (SVM) - gamma parameter
- k-Nearest Neighbors (KNN) - n_neighbors parameter
- Multi-Layer Perceptron (MLP) - alpha (L2 regularization) parameter
- XGBoost (XGB) - learning_rate parameter

**Datasets:**
- Zoo
- Mushroom
- Air Quality
- Student Performance
- Banknote Authentication
- Glass Identification

## Setup

### Requirements
- Python 3.8+
- pip or conda

### Installation

1. **Clone/download the repository** and navigate to the project directory:
```bash
cd ml-hyperparam-sensitivity
```

2. **Create a virtual environment (recommended):**
```bash
python -m venv mlproj
source mlproj/bin/activate  # On Windows: mlproj\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

The main dependencies are:
- numpy, pandas
- scikit-learn
- xgboost
- matplotlib, seaborn
- scipy
- openpyxl (for Excel export)

## Running the Analysis

### Using Jupyter Notebook

1. **Start Jupyter:**
```bash
jupyter notebook
```

2. **Open `hyperparam_sensitivity.ipynb`**

3. **Run cells sequentially** from top to bottom. Each cell is clearly labeled:
   - Cell 1: Import libraries
   - Cell 2: Install XGBoost
   - Cell 3: Define data loading functions
   - Cells 4-11: Exploratory data analysis
   - Cell 12: Prepare datasets with proper encoding
   - Cell 13: Define CV and sensitivity functions
   - Cell 14: Set hyperparameter grids
   - Cell 15: Run main sensitivity analysis
   - Cells 16+: Generate visualizations and reports

### Expected Runtime
- **Full pipeline:** ~15-30 minutes (depends on hardware)
- Bottleneck: XGBoost training on larger datasets

## Output Files

All results are saved to the `results/` directory:

### CSV Files
- `sensitivity_summary.csv` - Summary statistics for each model/dataset/hyperparameter
- `all_sensitivity_long.csv` - Complete sensitivity data in long format
- `optimal_hyperparameters.csv` - Best hyperparameter values and accuracies
- `robustness_analysis.csv` - Variance across different random seeds
- `dataset_characteristics.csv` - Dataset size, features, classes, imbalance ratios
- `{dataset}_{model}_sensitivity.csv` - Individual sensitivity curves

### PNG Visualizations
- `{dataset}_ALLMODELS_sensitivity.png` - Sensitivity curves for all models on each dataset
- `{dataset}_{model}_sensitivity.png` - Individual sensitivity curves
- `{dataset}_SMOOTHED_sensitivity.png` - Smoothed sensitivity curves with spline fitting
- `sensitivity_overview.png` - Bar chart of relative sensitivity across all analyses
- `model_comparison_heatmap.png` - Best accuracy heatmap by dataset and model
- `performance_distribution_example.png` - Boxplot of fold-level performance
- `all_models_performance_distribution_zoo.png` - Distribution plots for all models on Zoo dataset

### Excel Report
- `ANALYSIS_REPORT.xlsx` - Comprehensive Excel workbook with 6 sheets:
  1. Sensitivity Summary
  2. Optimal Hyperparameters
  3. Robustness Analysis
  4. Dataset Characteristics
  5. Model Comparison Matrix
  6. All Sensitivity Details

## Key Configuration Parameters

Edit these in Cell 1 to customize the analysis:

```python
RANDOM_STATE = 42      # Random seed for reproducibility
N_SPLITS = 5          # Number of CV folds
N_REPEATS = 3         # Number of repeated CV iterations
```

This creates **5 × 3 = 15 CV folds** per model/dataset/hyperparameter combination for stability.

## Data Requirements

The `data/` directory must contain:
- `zoo.csv`
- `agaricus-lepiota.data`
- `AirQualityUCI.csv`
- `student_prediction.csv`
- `data_banknote_authentication.txt`
- `glass.data`

All datasets are preprocessed automatically by the loading functions.

## Methodology

### Cross-Validation Strategy
- **Repeated Stratified K-Fold** (5 splits × 3 repeats)
- Ensures balanced class distribution
- Improves stability and reduces variance

### Sensitivity Metrics
For each hyperparameter:
- Mean CV accuracy
- Standard deviation of accuracy
- Min/max accuracy
- Normalized accuracy range (relative sensitivity)

### Robustness Analysis
- Evaluates consistency across different random seeds (42, 123, 999)
- Compares mean accuracy, std, min, max across seeds

## Output Interpretation

### Sensitivity Curves
- Steep curves = hyperparameter is sensitive (large impact on performance)
- Flat curves = hyperparameter is robust (minimal impact on performance)
- Error bands show ± 1 standard deviation

### Log-Scale Axes
For LR, SVM, MLP, and XGB (log-scale hyperparameters):
- X-axis uses logarithmic scale (powers of 10)
- "Reference" annotation marks $10^0$ for easier interpretation
- Helps visualize wide ranges of values

### Heatmap
- Green = high accuracy
- Red = low accuracy
- Shows which model/dataset combinations perform best

## Troubleshooting

**Issue: XGBoost installation fails**
- Solution: The notebook auto-installs XGBoost on first run

**Issue: Data files not found**
- Solution: Ensure `data/` folder exists in the same directory as the notebook
- Verify file names match exactly (case-sensitive on Linux/Mac)

**Issue: Out of memory or slow performance**
- Solution: Reduce `N_REPEATS` or `N_SPLITS` in Cell 1
- Or run individual datasets separately instead of the full pipeline

**Issue: Glass dataset causes XGBoost error**
- Solution: Notebook automatically handles Glass class remapping (1-7 → 0-6)



