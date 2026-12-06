import pandas as pd
import numpy as np
import re
import joblib
import warnings
from dataclasses import dataclass
from typing import Tuple, Optional
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

@dataclass
class ReviewDetectionConfig:
    min_reviews_per_product: int = 3
    confidence_threshold: float = 0.65
    suspicious_keywords_weight: float = 1.5

class ReviewDarkPatternDetector:
    def __init__(self, config: Optional[ReviewDetectionConfig] = None):
        self.config = config or ReviewDetectionConfig()
        self.model = None
        self.scaler = StandardScaler()
        self.sentiment_analyzer = SentimentIntensityAnalyzer()
        
        # Features defined globally within the class to avoid "KeyError: None"
        self.feature_columns = [
            'total_reviews', 'avg_rating', 'rating_std', 'rating_skew', 
            'five_star_percentage', 'avg_review_length', 'suspicious_score', 
            'avg_sentiment', 'sentiment_rating_correlation', 'review_similarity_score', 
            'unique_review_ratio', 'bot_pattern_score', 'vocabulary_richness', 
            'rating_text_consistency'
        ]

    def clean_csv(self, file_path: str) -> pd.DataFrame:
        """Loads and standardizes the CSV file."""
        try:
            df = pd.read_csv(file_path, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, encoding='latin1')
        
        df.columns = df.columns.str.strip()
        # Rename common variations to 'ProductName'
        rename_map = {'product_name': 'ProductName', 'title': 'ProductName', 'Product Name': 'ProductName'}
        df = df.rename(columns=rename_map)
        return df

    def extract_review_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.core.groupby.DataFrameGroupBy]:
        df['Rate'] = pd.to_numeric(df['Rate'], errors='coerce').fillna(3)
        features = pd.DataFrame()
        grouped = df.groupby('ProductName')
        
        features['ProductName'] = list(grouped.groups.keys())
        features['total_reviews'] = grouped.size().values
        features['avg_rating'] = grouped['Rate'].mean().values
        features['rating_std'] = grouped['Rate'].std().fillna(0).values
        
        # Rating Counts
        rc = df.groupby(['ProductName', 'Rate']).size().unstack(fill_value=0)
        for r in range(1, 6):
            features[f'rating_{r}_count'] = rc.get(r, 0).values if r in rc else 0
        
        features['rating_skew'] = (features['rating_5_count'] + features['rating_4_count']) / (features['rating_1_count'] + features['rating_2_count'] + 1)
        features['five_star_percentage'] = features['rating_5_count'] / features['total_reviews']
        
        # Text Metrics
        all_revs = grouped['Review'].apply(lambda x: ' '.join(x.astype(str))).values
        all_sums = grouped['Summary'].apply(lambda x: ' '.join(x.astype(str))).values
        
        features['avg_review_length'] = grouped['Review'].apply(lambda x: x.astype(str).str.len().mean()).values
        features['suspicious_score'] = np.array([min(sum(r.lower().count(p) for p in ['hurry', 'must buy', 'limited']), 20) for r in all_revs])
        features['avg_sentiment'] = np.array([(self.sentiment_analyzer.polarity_scores(r)['compound'] + 1) / 2 for r in all_revs])
        
        # Advanced Correlation/Similarity
        features['sentiment_rating_correlation'] = self._calc_corr(grouped)
        features['review_similarity_score'] = self._calc_sim(grouped)
        features['unique_review_ratio'] = np.array([len(set(g['Review'].astype(str))) / len(g) for _, g in grouped])
        features['bot_pattern_score'] = np.array([2 if len(set(r.split()))/(len(r.split())+1) < 0.3 else 0 for r in all_revs])
        features['vocabulary_richness'] = np.array([len(set(r.split())) / (len(r.split())+1) for r in all_revs])
        features['rating_text_consistency'] = self._calc_consist(grouped)
        
        return features, grouped

    def _calc_corr(self, grouped):
        corrs = []
        for _, g in grouped:
            if len(g) < 2: corrs.append(0); continue
            s = [self.sentiment_analyzer.polarity_scores(str(r))['compound'] for r in g['Review']]
            c = np.corrcoef(s, g['Rate'].values)[0, 1]
            corrs.append(c if not np.isnan(c) else 0)
        return np.array(corrs)

    def _calc_sim(self, grouped):
        from sklearn.metrics.pairwise import cosine_similarity
        sims = []
        for _, g in grouped:
            revs = g['Review'].astype(str).tolist()
            if len(revs) < 2: sims.append(0); continue
            try:
                v = CountVectorizer(ngram_range=(1,2), max_features=50).fit_transform(revs)
                m = cosine_similarity(v)
                sims.append((m.sum() - len(revs)) / (len(revs) * (len(revs)-1)))
            except: sims.append(0)
        return np.array(sims)

    def _calc_consist(self, grouped):
        scores = []
        for _, g in grouped:
            inc = 0
            for _, row in g.iterrows():
                sent = self.sentiment_analyzer.polarity_scores(str(row['Review']))['compound']
                if (row['Rate'] >= 4 and sent < -0.2) or (row['Rate'] <= 2 and sent > 0.3): inc += 1
            scores.append(1 - (inc/len(g)))
        return np.array(scores)

    def create_labels(self, features):
        y = np.zeros(len(features))
        # Rule-based labeling (Ground Truth)
        y[(features['five_star_percentage'] > 0.8) & (features['vocabulary_richness'] < 0.4)] = 1
        y[(features['review_similarity_score'] > 0.7) & (features['suspicious_score'] > 2)] = 1
        return y

    def run_training_pipeline(self, df: pd.DataFrame):
        """Standard pipeline for training and evaluation."""
        features, _ = self.extract_review_features(df)
        X = np.nan_to_num(features[self.feature_columns].values.astype(float))
        y = self.create_labels(features)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model = VotingClassifier(estimators=[
            ('rf', RandomForestClassifier(n_estimators=150, max_depth=8, class_weight='balanced', random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42))
        ], voting='soft').fit(X_train_scaled, y_train)
        
        # Evaluation
        y_pred = self.model.predict(X_test_scaled)
        print(f"\n✅ Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("\n📋 Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Normal', 'Dark Pattern']))
        
        joblib.dump(self, 'review_detector.pkl')
        return features

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    detector = ReviewDarkPatternDetector()
    
    # 1. Load and Clean
    df = detector.clean_csv("rating.csv")
    
    # 2. Train and Evaluate
    results = detector.run_training_pipeline(df)
    
    print("\n--- Processing Complete ---")