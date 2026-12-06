import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import pickle
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class DarkPatternDetector:
    """
    ML Model to detect dark patterns based on:
    1. Price difference (Offer %)
    2. Fake review patterns (high noreviews1 but low Rating)
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.threshold_score = 0.7  # Confidence threshold for flagging
        
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features for dark pattern detection
        """
        df_features = df.copy()
        
        # Feature 1: Price manipulation score
        # Higher offer % with suspiciously high fake reviews
        df_features['price_manipulation_score'] = df_features['Offer %'] / 100
        
        # Feature 2: Review authenticity score
        # If noreviews1 is high but star ratings don't match typical distribution
        total_ratings = df_features['star_5f'] + df_features['star_4f'] + \
                       df_features['star_3f'] + df_features['star_2f'] + \
                       df_features['star_1f']
        
        # Avoid division by zero
        total_ratings = total_ratings.replace(0, 1)
        
        # Calculate weighted average rating from stars
        df_features['calculated_rating'] = (
            (5 * df_features['star_5f'] + 4 * df_features['star_4f'] + 
             3 * df_features['star_3f'] + 2 * df_features['star_2f'] + 
             1 * df_features['star_1f']) / total_ratings
        )
        
        # Rating discrepancy (if provided Rating differs from calculated)
        df_features['rating_discrepancy'] = np.abs(
            df_features['Rating'] - df_features['calculated_rating']
        ) / 5
        
        # Feature 3: Review-to-rating ratio (fake review indicator)
        # High noreviews1 but low actual rating indicates fake reviews
        df_features['review_authenticity'] = (
            df_features['noreviews1'] / (df_features['norating1'] + 1)
        )
        
        # Feature 4: Star skewness (if most reviews are 5-star but overall rating is low)
        df_features['star_skew'] = (
            df_features['star_5f'] / (total_ratings + 1)
        ) * df_features['rating_discrepancy']
        
        # Feature 5: Dark pattern score (combined indicator)
        # Higher offer % + high noreviews1 + low rating = dark pattern
        df_features['dark_pattern_score'] = (
            (df_features['Offer %'] / 100) * 
            np.log1p(df_features['noreviews1']) * 
            (1 - df_features['Rating'] / 5)
        )
        
        # Feature 6: False scarcity indicator (if fulfilled1 is low but price high)
        df_features['false_scarcity'] = (
            (1 - df_features['fulfilled1']) * (df_features['price1'] > df_features['actprice1'])
        ).astype(float)
        
        return df_features
    
    def create_labels(self, df_features: pd.DataFrame) -> np.ndarray:
        """
        Create training labels based on rules:
        1. High offer % (>30%) AND high noreviews1 (>100) AND Rating < 4 = Dark pattern
        2. High review count but low Rating discrepancy = Dark pattern
        """
        # Rule-based labeling for training
        condition1 = (df_features['Offer %'] > 30) & \
                     (df_features['noreviews1'] > 100) & \
                     (df_features['Rating'] < 4)
        
        condition2 = (df_features['noreviews1'] > 200) & \
                     (df_features['rating_discrepancy'] > 0.3) & \
                     (df_features['review_authenticity'] > 10)
        
        condition3 = (df_features['Offer %'] > 30) & \
                     (df_features['noreviews1'] > df_features['norating1'] * 5)
        
        # 1 = Dark Pattern, 0 = Normal
        labels = np.where(condition1 | condition2 | condition3, 1, 0)
        
        return labels
    
    def train(self, df: pd.DataFrame, test_size: float = 0.2):
        """
        Train the dark pattern detection model
        """
        print("Engineering features...")
        df_features = self.engineer_features(df)
        
        # Select features for training
        feature_columns = [
            'Offer %', 'price_manipulation_score', 'rating_discrepancy',
            'review_authenticity', 'star_skew', 'dark_pattern_score',
            'false_scarcity', 'noreviews1', 'norating1'
        ]
        
        X = df_features[feature_columns].values
        y = self.create_labels(df_features)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Train Random Forest
        print("Training model...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            class_weight='balanced'
        )
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        print("\nModel Performance:")
        print(classification_report(y_test, y_pred, target_names=['Normal', 'Dark Pattern']))
        print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        print("\nFeature Importance:")
        print(feature_importance)
        
        return self
    
    def detect_dark_patterns(self, df: pd.DataFrame, return_flags: bool = True) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Detect dark patterns in new data and flag entries
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        # Engineer features
        df_features = self.engineer_features(df)
        
        feature_columns = [
            'Offer %', 'price_manipulation_score', 'rating_discrepancy',
            'review_authenticity', 'star_skew', 'dark_pattern_score',
            'false_scarcity', 'noreviews1', 'norating1'
        ]
        
        X = df_features[feature_columns].values
        X_scaled = self.scaler.transform(X)
        
        # Get predictions and probabilities
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)[:, 1]
        
        # Flag dark patterns with confidence score
        flags = probabilities >= self.threshold_score
        
        if return_flags:
            # Add flags to original dataframe (in-memory, no CSV)
            df_copy = df.copy()
            df_copy['is_dark_pattern'] = flags
            df_copy['dark_pattern_confidence'] = probabilities
            df_copy['dark_pattern_score'] = df_features['dark_pattern_score']
            
            # Add specific reason for flagging
            df_copy['dark_pattern_reason'] = self._get_reasons(df_features, predictions, probabilities)
            
            return df_copy, flags
        
        return df, flags
    
    def _get_reasons(self, df_features: pd.DataFrame, predictions: np.ndarray, 
                     probabilities: np.ndarray) -> pd.Series:
        """
        Generate reasons for dark pattern detection
        """
        reasons = []
        
        for idx in range(len(df_features)):
            if predictions[idx] == 1:
                reasons_list = []
                
                if df_features['Offer %'].iloc[idx] > 30:
                    reasons_list.append(f"High offer {df_features['Offer %'].iloc[idx]:.1f}%")
                
                if df_features['noreviews1'].iloc[idx] > 100:
                    reasons_list.append(f"High fake reviews ({df_features['noreviews1'].iloc[idx]:.0f})")
                
                if df_features['rating_discrepancy'].iloc[idx] > 0.2:
                    reasons_list.append("Rating manipulation detected")
                
                if df_features['dark_pattern_score'].iloc[idx] > 1:
                    reasons_list.append("High composite dark pattern score")
                
                reasons.append(f"{', '.join(reasons_list)} (Conf: {probabilities[idx]:.2f})")
            else:
                reasons.append("Normal")
        
        return pd.Series(reasons, index=df_features.index)
    
    def get_flagged_ids(self, df_with_flags: pd.DataFrame) -> List[Dict]:
        """Return flagged entries as list of dictionaries with metadata"""
        flagged = df_with_flags[df_with_flags['is_dark_pattern'] == True]
        
        results = []
        for _, row in flagged.iterrows():
            results.append({
                'id': row.get('id', 'N/A'),
                'title': row.get('title', 'N/A'),
                'maincateg': row.get('maincateg', 'N/A'),
                'platform': row.get('platform', 'N/A'),
                'confidence': row['dark_pattern_confidence'],
                'dark_pattern_score': row['dark_pattern_score'],
                'reason': row['dark_pattern_reason'],
                'metrics': {
                    'offer_percentage': row.get('Offer %', 0),
                    'review_count': row.get('noreviews1', 0),
                    'rating': row.get('Rating', 0),
                    'price_gap': row.get('actprice1', 0) - row.get('price1', 0)
                }
            })
        
        return results
    
    def save_model(self, filepath: str = 'dark_pattern_model.pkl'):
        """Save trained model to disk"""
        if self.model is None:
            raise ValueError("No model to save. Train first.")
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'threshold_score': self.threshold_score
            }, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str = 'dark_pattern_model.pkl'):
        """Load trained model from disk"""
        with open(filepath, 'rb') as f:
            saved_objects = pickle.load(f)
            self.model = saved_objects['model']
            self.scaler = saved_objects['scaler']
            self.threshold_score = saved_objects.get('threshold_score', 0.7)
        print(f"Model loaded from {filepath}")


# ============= USAGE EXAMPLE =============

# Create sample dataset (replace with your actual data loading)
def create_sample_data():
    """Create sample data for demonstration"""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'id': range(1, n_samples + 1),
        'title': [f'Product_{i}' for i in range(1, n_samples + 1)],
        'Rating': np.random.uniform(2.5, 5, n_samples),
        'maincateg': np.random.choice(['Electronics', 'Clothing', 'Home', 'Beauty'], n_samples),
        'platform': np.random.choice(['Amazon', 'Flipkart', 'Myntra'], n_samples),
        'price1': np.random.uniform(500, 5000, n_samples),
        'actprice1': np.random.uniform(500, 8000, n_samples),
        'Offer %': np.random.uniform(0, 70, n_samples),
        'norating1': np.random.randint(10, 1000, n_samples),
        'noreviews1': np.random.randint(0, 5000, n_samples),
        'star_5f': np.random.randint(0, 2000, n_samples),
        'star_4f': np.random.randint(0, 1500, n_samples),
        'star_3f': np.random.randint(0, 1000, n_samples),
        'star_2f': np.random.randint(0, 500, n_samples),
        'star_1f': np.random.randint(0, 300, n_samples),
        'fulfilled1': np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
    }
    
    df = pd.DataFrame(data)
    
    # Inject some dark patterns for demonstration
    dark_indices = np.random.choice(n_samples, 150, replace=False)
    df.loc[dark_indices, 'Offer %'] = np.random.uniform(40, 90, len(dark_indices))
    df.loc[dark_indices, 'noreviews1'] = np.random.uniform(500, 5000, len(dark_indices))
    df.loc[dark_indices, 'Rating'] = np.random.uniform(2.0, 3.5, len(dark_indices))
    df.loc[dark_indices, 'star_5f'] = np.random.uniform(300, 2000, len(dark_indices))
    df.loc[dark_indices, 'star_1f'] = np.random.uniform(100, 1000, len(dark_indices))
    
    return df


# Main execution
if __name__ == "__main__":
    # Load your dataset (replace with actual data loading)
    print("Loading dataset...")
    df = create_sample_data()  # Replace with your actual data loading
    print(f"Dataset shape: {df.shape}")
    
    # Initialize and train detector
    detector = DarkPatternDetector()
    
    # Train the model
    detector.train(df)
    
    # Detect dark patterns (in-memory, no CSV)
    print("\n" + "="*50)
    print("Detecting dark patterns...")
    df_with_flags, flags = detector.detect_dark_patterns(df, return_flags=True)
    
    # Get flagged entries
    flagged_items = detector.get_flagged_ids(df_with_flags)
    
    # Print results
    print(f"\nTotal entries analyzed: {len(df)}")
    print(f"Dark patterns detected: {flags.sum()}")
    print(f"Percentage: {flags.sum()/len(df)*100:.2f}%")
    
    # Show flagged items
    print("\n" + "="*50)
    print("FLAGGED DARK PATTERNS:")
    print("="*50)
    for i, item in enumerate(flagged_items[:10]):  # Show first 10
        print(f"\n{i+1}. ID: {item['id']} - {item['title']}")
        print(f"   Category: {item['maincateg']} | Platform: {item['platform']}")
        print(f"   Confidence: {item['confidence']:.2%}")
        print(f"   Reason: {item['reason']}")
        print(f"   Metrics: Offer {item['metrics']['offer_percentage']:.1f}%, "
              f"Reviews {item['metrics']['review_count']}, "
              f"Rating {item['metrics']['rating']:.1f}")
    
    # Save model for integration with other models
    detector.save_model('dark_pattern_detector.pkl')
    
    # Example: Combine with another model (pseudo-code)
    """
    # In your other model script:
    
    # Load this detector
    detector = DarkPatternDetector()
    detector.load_model('dark_pattern_detector.pkl')
    
    # Get flags for your data
    df_other_model_data = your_data_loading_function()
    df_flagged, flags = detector.detect_dark_patterns(df_other_model_data)
    
    # Use flags in your other model
    # For example, as a feature or filter
    df_flagged['dark_pattern_feature'] = flags.astype(int)
    
    # Continue with your other model training
    """