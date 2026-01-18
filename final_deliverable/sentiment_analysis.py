"""
this page is the sentiment analysis model for sector rotation that our group implemented
it generates sentiment features from our aa.csv which has financial news datan
#this was created so that we can use it in our random forest classifier to improve its accuracy
this file should be ran first to generate sentiment_features_for_rfc.csv
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import re
import joblib
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("SENTIMENT ANALYSIS - GENERATING FEATURES FOR RFC")
print("="*70)

#these are the sector keywords we included that were most popular within the news and best 
#relate to each of the 3 sectors 
SECTOR_KEYWORDS = {
    'defensive': [
        'consumer staples', 'utilities', 'healthcare', 'pharmaceutical', 'essential',
        'defensive', 'stable', 'dividend', 'safe haven', 'low volatility',
        'XLP', 'XLU', 'XLV', 'recession-proof', 'defensive stocks'
    ],
    'cyclical': [
        'financial', 'industrial', 'materials', 'energy', 'real estate', 'bank', 
        'manufacturing', 'construction', 'oil', 'gas', 'mining', 'cyclical',
        'XLF', 'XLI', 'XLB', 'XLE', 'XLRE', 'economic recovery', 'reopening'
    ],
    'growth': [
        'technology', 'communication', 'consumer discretionary', 'tech', 'software', 
        'internet', 'e-commerce', 'innovation', 'cloud', 'artificial intelligence',
        'XLK', 'XLC', 'XLY', 'growth stocks', 'disruptive', 'high growth'
    ]
}

ECONOMIC_KEYWORDS = {
    'expansion': ['growth', 'expansion', 'recovery', 'boom', 'bull market', 'strong', 'robust'],
    'recession': ['recession', 'slowdown', 'contraction', 'bear market', 'downturn', 'weak', 'crisis'],
    'inflation': ['inflation', 'price pressure', 'cpi', 'fed', 'interest rate', 'hike', 'hawkish'],
    'deflation': ['deflation', 'disinflation', 'dovish', 'rate cut']
}

def parse_date(date_str): #paring date from aa.csv the finanical news csv file
    try:
        date_str = str(date_str).strip()
        if date_str.startswith('\ufeff'):
            date_str = date_str[1:]
        if '—' in date_str:
            date_str = date_str.split('—')[0].strip()
        return pd.to_datetime(date_str, format='%B %d, %Y', errors='coerce')
    except:
        return pd.NaT
#### DATA CLEANING AND LOADING FOR SENTIMENT ANALYSIS#####
#first we want to load and clean all the aa.csv financial news data
def load_news_data(filepath='aa.csv'):
    print(f"\n1. Loading news data from {filepath}...")
    try:
        df = pd.read_csv(filepath)
        df['Date'] = df['Date'].apply(parse_date)
        df = df.dropna(subset=['Date'])
        df['Date'] = df['Date'].dt.tz_localize(None)
        
        print(f"Loaded {len(df)} articles")
        print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
        return df
    except Exception as e:
        print(f"Error: {e}")
        return None
#time to train our sentiment model on the news data we get!
def train_sentiment_model(df, text_col='Text', label_col='Mark'):
    print("\n2. training sentiment model...")
    
    if label_col not in df.columns:
        print(" No sentiment labels found")
        return None, None
    
    X = df[text_col].astype(str)
    y = df[label_col].astype(str)
    
    #removing the samples that arent valid #DATA CLEANING FOR SENTIMENT analysis
    valid_idx = ~(X.isna() | y.isna())
    X = X[valid_idx]
    y = y[valid_idx]
    
    # split for evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # training the vectorizer and model
    vectorizer = TfidfVectorizer(
        stop_words='english',
        max_features=2000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.8
    )
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    clf = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    clf.fit(X_train_vec, y_train)
    
    #these are our evaluation metrics of the sentiment analysis model only
    y_pred = clf.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Sentiment model accuracy: {accuracy:.1%}")
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Save model
    joblib.dump(clf, 'sentiment_model.pkl')
    joblib.dump(vectorizer, 'sentiment_vectorizer.pkl')
    print(" Saved model files")
    
    return clf, vectorizer, accuracy #im also returning accuracy so that we can visualize it later and see

 #here we need to count the sector keywords in the text
def count_sector_mentions(text, sector_keywords):
    text_lower = text.lower()
    mentions = {}
    for sector, keywords in sector_keywords.items():
        count = sum(1 for kw in keywords if kw.lower() in text_lower)
        mentions[sector] = count
    return mentions
#we need to count the econ signal keywords in the text
def count_economic_signals(text, economic_keywords):
    text_lower = text.lower()
    signals = {}
    for regime, keywords in economic_keywords.items():
        count = sum(len(re.findall(r'\b' + re.escape(kw.lower()) + r'\b', text_lower)) 
                   for kw in keywords)
        signals[regime] = count
    return signals

def extract_article_features(df, clf, vectorizer, text_col='Text'):
    print("\n3. Extracting article-level features...")
    features = []
    
    for idx, row in df.iterrows():
        text = str(row[text_col])
        feature_dict = {}
        
        # were calculating and getting the sentiment score
        if clf and vectorizer:
            try:
                text_vec = vectorizer.transform([text])
                sentiment = clf.predict(text_vec)[0]
                confidence = np.max(clf.predict_proba(text_vec))
                feature_dict['sentiment'] = 1 if sentiment == '1' else -1
                feature_dict['confidence'] = confidence
            except:
                feature_dict['sentiment'] = 0
                feature_dict['confidence'] = 0
        else:
            feature_dict['sentiment'] = 0
            feature_dict['confidence'] = 0
        
        # counting the sector mentions
        sector_counts = count_sector_mentions(text, SECTOR_KEYWORDS)
        for sector, count in sector_counts.items():
            feature_dict[f'{sector}_mentions'] = count
            feature_dict[f'{sector}_weighted_sentiment'] = (
                feature_dict['sentiment'] * count if count > 0 else 0
            )
        
        # counting the economic signals
        econ_signals = count_economic_signals(text, ECONOMIC_KEYWORDS)
        for regime, count in econ_signals.items():
            feature_dict[f'{regime}_signals'] = count
        
        features.append(feature_dict)
    
    features_df = pd.DataFrame(features)
    features_df['date'] = df['Date'].values
    features_df['month'] = pd.to_datetime(features_df['date']).dt.to_period('M')
    
    print(f"Extracted {len(features_df.columns)} features from {len(features_df)} articles")
    return features_df

def create_monthly_features(article_features):
    print("\ntesting here we're basically aggregating to monthly features...") 
    monthly_data = []
    for month, group in article_features.groupby('month'):
        month_dict = {'month': month}
        
        # this captures the overall sentiment so were using avg sentiment, etc
        month_dict['avg_sentiment'] = group['sentiment'].mean()
        month_dict['sentiment_volatility'] = group['sentiment'].std()
        month_dict['positive_ratio'] = (group['sentiment'] > 0).mean()
        month_dict['article_count'] = len(group)
        
        # these are sector-specific
        for sector in SECTOR_KEYWORDS.keys():
            month_dict[f'{sector}_mentions'] = group[f'{sector}_mentions'].sum()
            month_dict[f'{sector}_avg_sentiment'] = group[f'{sector}_weighted_sentiment'].mean()
            month_dict[f'{sector}_mention_pct'] = (group[f'{sector}_mentions'] > 0).mean()
        
        # these are economic signals
        for regime in ECONOMIC_KEYWORDS.keys():
            month_dict[f'{regime}_signals'] = group[f'{regime}_signals'].sum()
        
        monthly_data.append(month_dict)
    
    monthly_df = pd.DataFrame(monthly_data)
    
    # were adding predictive features
    monthly_df = add_predictive_features(monthly_df)
    
    print(f"Created {len(monthly_df.columns)} monthly features for {len(monthly_df)} months")
    return monthly_df

def add_predictive_features(monthly_df): #were adding features to help the classifier distinguish bw the three sector groups
    print("\n5. making predictive features for RFC...")
    
    # first we want to always fill in NaN in sentiment volatility with 0.01 to avoid division by zero
    monthly_df['sentiment_volatility'] = monthly_df['sentiment_volatility'].fillna(0.01)
    
    # these are indicators of defensive (fear-driven)
    monthly_df['defensive_fear_score'] = (
        monthly_df['defensive_avg_sentiment'] * monthly_df['recession_signals']
    ) / (monthly_df['article_count'] + 1)
    
    monthly_df['defensive_stability'] = (
        monthly_df['defensive_mentions'] / (monthly_df['sentiment_volatility'] + 0.01)
    )
    # these are the indicators of cyclical (an example is economic expansion)
    monthly_df['cyclical_expansion_score'] = (
        monthly_df['cyclical_avg_sentiment'] * monthly_df['expansion_signals']
    ) / (monthly_df['article_count'] + 1)
    
    monthly_df['cyclical_momentum'] = monthly_df['cyclical_avg_sentiment'].diff().fillna(0)
    
    # these are indicators of growth features (so innovation/tech)
    monthly_df['growth_innovation_score'] = (
        monthly_df['growth_avg_sentiment'] * monthly_df['growth_mentions']
    ) / (monthly_df['article_count'] + 1)
    
    monthly_df['growth_tech_strength'] = monthly_df['growth_avg_sentiment'].rolling(3).mean().fillna(0)
    
    #these are the rotation indicators features
    monthly_df['risk_on_score'] = (
        (monthly_df['cyclical_avg_sentiment'] + monthly_df['growth_avg_sentiment']) / 2
        - monthly_df['defensive_avg_sentiment']
    )
    
    monthly_df['economic_expansion_index'] = (
        monthly_df['expansion_signals'] - monthly_df['recession_signals']
    )
    
    # these are the sector pref indicators
    monthly_df['prefer_defensive'] = (
        (monthly_df['defensive_avg_sentiment'] > monthly_df['cyclical_avg_sentiment']).astype(int) *
        (monthly_df['recession_signals'] > monthly_df['expansion_signals']).astype(int)
    )
    monthly_df['prefer_cyclical'] = (
        (monthly_df['cyclical_avg_sentiment'] > monthly_df['defensive_avg_sentiment']).astype(int) *
        (monthly_df['expansion_signals'] > monthly_df['recession_signals']).astype(int)
    ) 
    monthly_df['prefer_growth'] = (
        (monthly_df['growth_avg_sentiment'] > monthly_df['defensive_avg_sentiment']).astype(int) *
        (monthly_df['growth_mentions'] > monthly_df['defensive_mentions']).astype(int)
    )
    
    # we want to always fill in any nan values
    monthly_df = monthly_df.fillna(0)
    
    print(f"testing here by...added predictive features")
    return monthly_df

def save_features(monthly_df, filename='sentiment_features_for_rfc.csv'):
    """save  these features so that we can add them into our RFC to improve it :)"""
    print(f"\n6. Saving features to {filename}...")
    
    # convert the period to timestamp so that its compatible w CSV 
    output_df = monthly_df.copy()
    output_df['month'] = output_df['month'].dt.to_timestamp()
    
    output_df.to_csv(filename, index=False)
    print(f"   ✓ Saved {output_df.shape[0]} months with {output_df.shape[1]} features")
    print(f"   Date range: {output_df['month'].min().date()} to {output_df['month'].max().date()}")
    
    return filename

#we decided to visualize some features to really understand this sentiment data
def visualize_features(monthly_df, sentiment_accuracy=None):
    print("\n7. Making the visualizations now...")
    if len(monthly_df) < 2:
        print("not enough data to visualize")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    if hasattr(monthly_df['month'], 'dt'):
        months_str = monthly_df['month'].dt.strftime('%Y-%m').tolist()
    else:
        months_str = [str(m) for m in monthly_df['month']]
    
    # economic Signals Over Time
    economic_indicators = [
        ('expansion_signals', 'Expansion', 'green'),
        ('recession_signals', 'Recession', 'red'),
        ('inflation_signals', 'Inflation', 'orange'),
        ('deflation_signals', 'Deflation', 'blue')
    ]
    
    for col, label, color in economic_indicators:
        if col in monthly_df.columns:
            ax1.plot(months_str, monthly_df[col], color=color, marker='o', 
                    label=label, linewidth=2, markersize=4)
    
    ax1.set_title('Economic Signals Over Time', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Month')
    ax1.set_ylabel('Signal Count')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # show accuracy is what this is for 
    ax2.set_title('Sentiment Model Performance', fontsize=14, fontweight='bold')
    ax2.axis('off')  # Turn off axes for text display
    
    if sentiment_accuracy is not None:
        # accuracy will be shown hopefully as large text
        accuracy_text = f"Model Accuracy: {sentiment_accuracy:.1%}"
        color = 'green' if sentiment_accuracy > 0.5 else 'red'
        
        ax2.text(0.5, 0.7, accuracy_text, 
                fontsize=24, fontweight='bold', 
                color=color, ha='center', va='center',
                transform=ax2.transAxes)
        
        # more info like confidence
        if 'confidence' in monthly_df.columns:
            avg_confidence = monthly_df['confidence'].mean()
            confidence_text = f"Avg Confidence: {avg_confidence:.1%}"
            ax2.text(0.5, 0.5, confidence_text,
                    fontsize=16, fontweight='normal',
                    color='purple', ha='center', va='center',
                    transform=ax2.transAxes)
        
        if 'article_count' in monthly_df.columns:
            total_articles = monthly_df['article_count'].sum()
            articles_text = f"Total Articles: {total_articles:,}"
            ax2.text(0.5, 0.3, articles_text,
                    fontsize=14, fontweight='normal',
                    color='blue', ha='center', va='center',
                    transform=ax2.transAxes)
    
    else:
        # if no acc available
        fallback_text = "No accuracy data available"
        ax2.text(0.5, 0.5, fallback_text,
                fontsize=16, fontweight='bold',
                color='gray', ha='center', va='center',
                transform=ax2.transAxes)
        
        if 'confidence' in monthly_df.columns:
            avg_confidence = monthly_df['confidence'].mean()
            confidence_text = f"Avg Confidence: {avg_confidence:.1%}"
            ax2.text(0.5, 0.3, confidence_text,
                    fontsize=14, fontweight='normal',
                    color='purple', ha='center', va='center',
                    transform=ax2.transAxes)
    
    plt.tight_layout()
    plt.savefig('sentiment_features_visualization.png', dpi=300, bbox_inches='tight')
    print("The visualization was saved as 'sentiment_features_visualization.png'")
    plt.show()

def print_summary(monthly_df):
    """Print summary statistics"""
    print("\n" + "="*70)
    print("FEATURE SUMMARY")
    print("="*70)
    
    print(f"\nTotal features created: {len(monthly_df.columns)}")
    print(f"Number of months: {len(monthly_df)}")
    
    print("\nKey feature statistics:")
    key_features = [
        'risk_on_score', 'defensive_fear_score', 'cyclical_expansion_score',
        'growth_innovation_score', 'economic_expansion_index'
    ]
    
    for feat in key_features:
        if feat in monthly_df.columns:
            print(f"  {feat}:")
            print(f" the mean is : {monthly_df[feat].mean():.3f}, Std: {monthly_df[feat].std():.3f}")
            print(f"  the range is: [{monthly_df[feat].min():.3f}, {monthly_df[feat].max():.3f}]")

def main():
    """Main execution"""
    
    #first we want to load al of the financial news information which is in aa.csv
    df = load_news_data('aa.csv')
    if df is None or df.empty:
        print("\n✗ Cannot proceed without data")
        return
    
    # now we can train our sentiment model we made
    clf, vectorizer, sentiment_accuracy = train_sentiment_model(df)
    if clf is None:
        print("\n✗ Cannot proceed without sentiment model")
        return
    
    article_features = extract_article_features(df, clf, vectorizer) 
    monthly_features = create_monthly_features(article_features)
    filename = save_features(monthly_features)

    visualize_features(monthly_features, sentiment_accuracy)

    print_summary(monthly_features)
    
    print("\n" + "="*70)
    print("SENTIMENT ANALYSIS is done yay!")
    print("="*70)
    print(f"\nFeatures saved to: {filename}")
    print("NOW: u can run sector_rotation_classifier.py to train RFC model")

if __name__ == "__main__":
    main()