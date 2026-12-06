import pandas as pd
import numpy as np
import joblib
import pickle
import warnings
from dataclasses import dataclass # Mandatory import for the decorator
from typing import Dict, List, Tuple, Optional
from price import DarkPatternDetector
from rating import ReviewDarkPatternDetector

warnings.filterwarnings('ignore')

# ======================================================================
# 1. THE BLUEPRINTS (Place these BEFORE loading the models)
# ======================================================================

@dataclass
class ReviewDetectionConfig:
    """Blueprint for the configuration object"""
    min_reviews_per_product: int = 3
    confidence_threshold: float = 0.65
    suspicious_keywords_weight: float = 1.5
    sentiment_anomaly_threshold: float = 0.3

class ReviewDarkPatternDetector:
    """Blueprint for the Review Detector"""
    def __init__(self, config=None):
        self.config = config or ReviewDetectionConfig()
        self.model = None
        self.scaler = None
        self.feature_columns = []

    def extract_review_features(self, df: pd.DataFrame):
        # We need this method defined so the ensemble can call it
        df['Rate'] = pd.to_numeric(df['Rate'], errors='coerce').fillna(3)
        grouped = df.groupby('ProductName')
        features = pd.DataFrame()
        features['ProductName'] = list(grouped.groups.keys())
        return features, grouped

# ======================================================================
# 2. FINAL ENSEMBLE SYSTEM
# ======================================================================

class FinalEnsembleSystem:
    def __init__(self, price_model_path, review_model_path):
        print("📂 Loading saved models...")
        # We use 'rb' for reading binary files
        with open(price_model_path, 'rb') as f:
            self.price_model = joblib.load(f)
        with open(review_model_path, 'rb') as f:
            self.review_detector = joblib.load(f)
        print("✅ Models Linked.")

    def predict_ensemble(self, price_data_row, review_data_product):
        # --- Model 1: Price Confidence ---
        price_features = np.array([[price_data_row['actprice1']]])
        expected_offer = self.price_model.predict(price_features)[0]
        price_score = min(abs(price_data_row['Offer %'] - expected_offer) / 50, 1.0)

        # --- Model 2: Review Confidence ---
        review_features, _ = self.review_detector.extract_review_features(review_data_product)
        X_review = self.review_detector.scaler.transform(review_features[self.review_detector.feature_columns])
        review_score = self.review_detector.model.predict_proba(X_review)[0][1]

        # --- Model 3: Weighted Verdict ---
        final_score = (0.6 * price_score) + (0.4 * review_score)
        
        if final_score > 0.75:
            verdict = "🚨 HIGH CONFIDENCE DARK PATTERN"
        elif final_score > 0.5:
            verdict = "⚠️ SUSPICIOUS"
        else:
            verdict = "✅ CLEAN"
            
        return verdict, final_score

# ==========================================
# 3. EXECUTION & SAVING
# ==========================================
if __name__ == "__main__":
    # Ensure these .pkl files exist in your folder
    ensemble_system = FinalEnsembleSystem('dark_pattern_detector.pkl', 'review_detector.pkl')

    # Save the entire SYSTEM as one pkl file
    joblib.dump(ensemble_system, 'ensemble_model_v3.pkl')
    print("💾 Model 3 (Ensemble System) saved successfully as ensemble_model_v3.pkl")
    
#visualtisation and model accuracy and classification report 
