# Blackjack Analysis

Machine learning system that analyzes blackjack simulation data to predict optimal player actions (Hit/Stand/Double/Split) based on hand composition and dealer upcard.

## What It Does

- Trains ML models on 500k blackjack simulation samples
- Predicts optimal actions using Logistic Regression, Random Forest, XGBoost, Neural Networks
- Uses ensemble methods (Voting Classifier) combining top performers
- Generates win probability predictions with regression models
- Provides interactive command-line interface for recommendations

Controls:
- Run recommender: `python blackjack_recommender.py`
- Input player hand: `[10, 11]` or `K A` or `10 11`
- Input dealer upcard: `6` or `A` for Ace
- Face cards: J, Q, K = 10, A = 11

## How It Works

1. **Data Loading**: Loads blackjack simulation CSV with hands, actions, outcomes
2. **Feature Engineering**: Creates features (player_total, is_soft, is_pair, can_split, can_double, dealer_upcard)
3. **Model Training**: Trains multiple classification models on optimal actions
4. **Ensemble**: Combines top models with Voting Classifier
5. **Prediction**: Takes player hand and dealer upcard, outputs recommended action
6. **Visualization**: Generates heatmaps showing optimal strategies

## Dependencies

- `pandas` - Data manipulation
- `numpy` - Numerical operations
- `scikit-learn` - Machine learning models
- `xgboost` - Gradient boosting
- `matplotlib` - Visualization

## Technical Details

- Dataset: 500k samples from blackjack simulation
- Model Types: Logistic Regression, Random Forest, XGBoost, Neural Networks, Ensemble
- Evaluation Metrics: MSE, MAE, R² for regression; accuracy for classification
- Output: Trained model (.pkl) and recommendation system
- Dataset Source: Kaggle blackjack hands dataset
