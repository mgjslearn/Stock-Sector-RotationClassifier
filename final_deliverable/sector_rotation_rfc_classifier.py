import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
from fredapi import Fred
import warnings
warnings.filterwarnings('ignore')
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.over_sampling import SMOTE
import joblib
from sklearn.decomposition import PCA

# initializations and configurations we needed for this project
FRED_API_KEY = 'bc5c424fe1611db5e38061d3c49ce2ab'
SENTIMENT_FILE = 'sentiment_features_for_rfc.csv' #our sentiment analysis.py will generate this file and data
ETF_FILE = 'all_sectors.csv'
RESULT_IMAGE = 'improved_classifier_results.png'

#Firstly, the goal of our project as mentioned in our project proposal is to PREDICT WHICH SECTOR WILL OUTPERFORM THE NEXT MONTH
# We want to classify which of the three groups of sectors (Defensive, Sensitive, Cyclical) will have the highest return next month.

defensive_sectorList = ['XLP', 'XLU', 'XLV']  # Consumer Staples, Utilities, Health Care, Industrials
cyclical_sectorList = ['XLB', 'XLF', 'XLI', 'XLRE', 'XLE']  # Consumer Discretionary, Financials, Industrials
growth_sectorList = ['XLY', 'XLC' ,'XLK']  # Technology, Communication Services
all_sectorList = defensive_sectorList + cyclical_sectorList + growth_sectorList

#im going to initilalize the groups of sectors here and assign them
SECTOR_GROUPS = {
    'Defensive': defensive_sectorList,
    'Cyclical': cyclical_sectorList,
    'Growth': growth_sectorList
}
print("="*70)
print("IMPROVED RFC PIPELINE WITH THE SENTIMENT FEATURE DATA INCLUDED!")
print("="*70)

# Secondly, we want to load all of the macroeconomic data that we planned to take into account in our project proposal
# load macro data, sentiment data, pull fred data, stick cpi, fed funds
def load_macro_data(api_key=FRED_API_KEY, start='2010-01-01', end='2024-12-31'):
    print("loading macro data from fred api:)")
    fred = Fred(api_key = api_key)
    #there are certain indicators from fred that our project wanted to focus on so the ones below are those
    indicators = {
        'GDP':'GDP',
        'Unemployment Rate':'UNRATE',
        'Interest Rate':'FEDFUNDS',
        'Consumer Confidence':'UMCSENT',
        'Inflation Sticky CPI':'CORESTICKM159SFRBATL'

    }

    macro = {}
    for eachName, coderel in indicators.items():
        try:
            s = fred.get_series_latest_release(coderel)
            s.index = pd.to_datetime(s.index)
            s = s.loc[start:end]
            macro[eachName] = s
            print(f" {eachName}")
        except Exception as e: 
            print(f"{eachName} failed to load: {e}")
    macro_df = pd.DataFrame(macro)
    macro_df = macro_df.resample('M').ffill()
    macro_df.index = macro_df.index.to_period('M').to_timestamp('M')
    print(f"macro shape: {macro_df.shape}")
    return macro_df

#Now that we have the macro feature/indicator data, we also worked on a sentiment analysis model 
#to generate different sentiment features that we can use in our improved RFC model so our next step is laoding that
#by using the csv file that our model generates in the sentiment_analysis.py file

def load_sentiment(sentiment_file = SENTIMENT_FILE):
    print("Loading sentiment data :) ")
    if not os.path.exists(sentiment_file):
        print(" we could not find your sentiment csv file generated, so we will not be using sentiment data")
        return None
    s = pd.read_csv(sentiment_file)
    s['month'] = pd.to_datetime(s['month'])
    s = s.set_index('month')
    s.index = s.index.to_period('M').to_timestamp('M')
    
    #now that our team loaded these sentiment data from our sentiment analysis model,
    #we realized we should extract the important sentiment features and use those to help strengthen our 
    #random forest classifier

    sentDataToKeep = [
        'economic_expansion_index',
        'expansion_signals',
        'cyclical_expansion_score',
        'defensive_fear_score',
        'growth_innovation_score',
        'risk_on_score',
        'defensive_avg_sentiment',
        'cyclical_avg_sentiment',
        'growth_avg_sentiment'
    ]
    available = [column for column in sentDataToKeep if column in s.columns]
    s = s[available].ffill().fillna(0)
    print(f"using {len(available)}) sentiment features: {available}")
    return s
#there is more data to load, so next we have the sector etf data (this was also in our group's project proposal)
def load_sector_data(etf_file=ETF_FILE):
    print("loading sector etf data..")
    etf = pd.read_csv(etf_file)
    etf['date'] = pd.to_datetime(etf['date'])
    #we realized we need to create a month end index when loading the sector data
    etf['month'] = etf['date'] + pd.offsets.MonthEnd(0)
    
    #then we decided to group the sector data by month,ticker so that we can take the last price of ea month
    pricePerMonth = etf.groupby(['month', 'ticker'])['close'].last().unstack()
    #now we chose to calculate the monthly returns and we can do this by using pct change
        #we referenced this documentation: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.pct_change.html
    monReturns = pricePerMonth.pct_change().dropna()
    monReturns.index = monReturns.index.to_period('M').to_timestamp('M')
    #now i need to clean the missing vals from the data
    monReturns = monReturns.fillna(method='ffill').dropna()
    print(f"sector returns data is in shape {monReturns.shape}")
    return monReturns

# DATA PROCESSING METHOD - FEATURE ENGINEERING
# below we are creating features including 
# sector momentum, market-relative (vs SPI (standard)), group averages(def/cyc/growth)
# macro lags, pct chanages, rolling averages
# rolling zscores for stabilization
# 
# our group found that adding these features really helped improve accuracy
def build_features(returns, macro, sentiment=None):
    print("Building features now!")
    df =returns.copy()

    #we need a benchmark however to compare our returns of sectors with 
    #this is why we're using SPY (which is a standard that can be compared against)
    # if spy isn't available then we're telling it to calculate the avg of all the sectors
    if 'SPY' in returns.columns:
        df['SPY'] = returns['SPY'] #if we have spy then we'll compare against this as a benchmark
    else:
        df['SPY'] = returns.mean(axis=1) #avg of all the sectors
    
    #now we're building the sector momentum& relative to spy features for ea sector
    #to get these rolling mean values we referenced this documentation 
        #https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.rolling.html
    for s in all_sectorList:
        if s in returns.columns:
            df[f'{s}_mom3'] = returns[s].rolling(3).mean()
            df[f'{s}_mom12'] = returns[s].rolling(12).mean()
            df[f'{s}_rel_spy'] = returns[s] - df['SPY']
    #we're also calcualting this for each group of sectors 
    df['Defensive'] = returns[defensive_sectorList].mean(axis=1)
    df['Growth'] = returns[growth_sectorList].mean(axis=1)
    df['Cyclical'] = returns[cyclical_sectorList].mean(axis=1)

    #getting the relative calculations is also helpful so we are collecting this
    df['def_vs_growth'] = df['Defensive'] -  df['Growth']
    df['cyc_vs_def'] = df['Cyclical'] -  df['Defensive']

    #now its time to do the macro features
    macro_feats = macro.copy()
    for col in macro_feats.columns:
        macro_feats[f'{col}_lag1'] = macro_feats[col].shift(1)
        macro_feats[f'{col}_pct'] = macro_feats[col].pct_change()
        macro_feats[f'{col}_roll3'] = macro_feats[col].rolling(3).mean()
    #now its time to combine everything
    merged = df.merge(macro_feats, left_index =True, right_index = True, how='left')
    #we also want to incorporate the sentiment information that we got from our sentiment analysis model
    if sentiment is not None:
        merged = merged.merge(sentiment, left_index =True, right_index = True, how='left')
    #finally now that we merged everything we just have to forward fill anything that has gaps as we learned in class
    merged = merged.fillna(method ='ffill').fillna(0)

    #we also decided to add rolling zscores to our list of computed features so heres the below
    eps = 1e-9
    for col in merged.columns:
        mean_roll = merged[col].rolling(12, min_periods=3).mean()
        std_roll = merged[col].rolling(12, min_periods=3).std().replace(0,eps)
        merged[f'{col}_z'] = (merged[col] - mean_roll) / std_roll
    if 'SPY' in merged.columns:
        merged = merged.drop(columns=['SPY'])
    print(f"Final feature frame shape: {merged.shape}")
    return merged

#now that our group loaded all the data, has all features needed and we calculated everything needed
# we need to come up with the best next sector (the purpose of our project)
def create_target(returns, horizon=1):
    print("creating a target var by group")
    def_returns = returns[defensive_sectorList].mean(axis=1) 
    cyc_returns = returns[cyclical_sectorList].mean(axis=1) 
    growth_returns = returns[growth_sectorList].mean(axis=1) 

    group = pd.DataFrame({
        'Defensive': def_returns,
        'Cyclical': cyc_returns,
        'Growth' : growth_returns
    })
    #so the best group next month would be
    group['Best_Sector'] = group.idxmax(axis=1).shift(-horizon)
    group = group.dropna(subset=['Best_Sector'])
    print("target distribution ")
    print(group['Best_Sector'].value_counts())
    return group['Best_Sector']

#finally we're training 
#at a high level we are thinking that to train
#we need to 1) align the indices, split our test and train by time, scale the data as needed, then 
#as we learned in class we will use select k to select K best features
#then in order to handle multiclass - we learned through the below documentation
    #https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html
#that SMOTE handles multiclass (which is what we are doing classification for, its not a binary)
#finally we can fine tune our random forest as needed with timeseriessplit

def train_and_evaluate(all_features, target, test_ratio=0.35, top_k_features=40, n_pca_components=40):
    print("prepping training data")

    data = all_features.copy().join(target, how='inner')
    data = data.dropna(subset=['Best_Sector'])

    x = data.drop(columns=['Defensive', 'Cyclical', 'Growth', 'Best_Sector'], errors='ignore')
    y = data['Best_Sector']

    # Time-based split
    indexToSplit = int(len(data) * (1 - test_ratio))
    x_train = x.iloc[:indexToSplit].replace([np.inf, -np.inf], 0).fillna(0)
    x_test = x.iloc[indexToSplit:].replace([np.inf, -np.inf], 0).fillna(0)
    y_train = y.iloc[:indexToSplit]
    y_test = y.iloc[indexToSplit:]

    print(f" Train samples: {len(x_train)}), Test Samples: {len(x_test)}")
    print("train label count: ")
    print(y_train.value_counts())
    print("test label count: ")
    print(y_test.value_counts())
    
    ################DATA PROCESSING METHOD : STANDARDIZATION #################
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    ################### UNSUPERVISED LEARNING ALGORITHM - PCA ###############
    n_components = min(n_pca_components, x_train_scaled.shape[1])
    pca = PCA(n_components=n_components)
    x_train_pca = pca.fit_transform(x_train_scaled)
    x_test_pca = pca.transform(x_test_scaled)
    selected_cols = [f'PC{i+1}' for i in range(n_components)]
    print(f"PCA applied, reduced to {n_components} components")

    ################## SUPERVISED LEARNING ALGORITHM - SELECT K BEST WITH LABELS
    #now its time for SELECT K BEST to select the top k features were going to use
    k_best = min(top_k_features, x_train_pca.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k_best)
    x_train_sel = selector.fit_transform(x_train_pca, y_train)
    x_test_sel = selector.transform(x_test_pca)
    selected_cols = list(np.array(selected_cols)[selector.get_support()])
    print(f"Selected top {k_best} features after PCA: {selected_cols}")

    #Then were going to use smote to help balance for multiclass classifier
    try: 
        min_count = y_train.value_counts().min()
        k_neighbors = min(3, max(1,min_count-1))
        smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
        x_train_bal,y_train_bal = smote.fit_resample(x_train_sel, y_train)
        print("we used smote, new label counts")
        print(pd.Series(y_train_bal).value_counts())
    except Exception as e:
        print(f"smote failed: {e}) so in this case were not oversampling")
        x_train_bal, y_train_bal = x_train_sel, y_train
    #now were finetuning so were finding hyperparams using time split
    print("fine tune rfc using randomized search cv w timeseries")
    base_clf = RandomForestClassifier(random_state=42, n_jobs=-1, class_weight='balanced_subsample', bootstrap=True, oob_score=True)
    param_dist = {
        'n_estimators': [200, 350, 500, 700],
        'max_depth': [6,10,15,20,None],
        'min_samples_split': [2,3,5],
        'min_samples_leaf': [1,2,4], 
        'max_features': ['sqrt', 'log2', 0.25, 0.5]
        }
    tscv = TimeSeriesSplit(n_splits=4)
    rnd = RandomizedSearchCV(base_clf, param_distributions=param_dist, n_iter=25, cv=tscv, scoring='accuracy', verbose=1, random_state=42)
    rnd.fit(x_train_bal, y_train_bal)
    print("best params: ", rnd.best_params_)
    best_clf = rnd.best_estimator_

    #finally were going to make sure we can fit this rfc on our balanced training data
    best_clf.fit(x_train_bal, y_train_bal)
    #and we're instead going to do predictions no this balanced version 
    y_pred = best_clf.predict(x_test_sel)
    y_proba = best_clf.predict_proba(x_test_sel)

    ######### FINALLY ITS EVALUATION TIME : ) ##########
    #were going to get accuracy, confusion matrix and well also use classification report for more info
    acc = accuracy_score(y_test, y_pred)
    print(f"\n Final Test Accuracy: {acc:.3f}")
    print("\n classification report: ")
    print(classification_report(y_test, y_pred, zero_division=0))
    confusionMatVar = confusion_matrix(y_test, y_pred, labels=['Defensive', 'Cyclical', 'Growth'])
    cm_df = pd.DataFrame(confusionMatVar, index = ['Actual_Defensive', 'Actual_Cyclical', 'Actual_Growth'], 
                         columns = ['Pred_Defensive','Pred_Cyclical', 'Pred_Growth'])
    print("\nConfusion matrix:\n ",confusionMatVar)

    #feat importances
    importances = best_clf.feature_importances_
    feat_imp = pd.DataFrame({
        'feature': selected_cols,
        'importance': importances
    }).sort_values('importance', ascending=False)

    # save model, scaler, selector
    joblib.dump({'model': best_clf, 'scaler': scaler, 'selector': selector, 'selected_features': selected_cols}, 'rfc_pipeline.joblib')
    print("Saved pipeline to rfc_pipeline.joblib")

    # time to visualize all our evaluations
    visualize_results(acc, cm_df, feat_imp)
    return best_clf, acc, cm_df, feat_imp


#this just produces some neat visualizations for the evaluations metrics of our team's choice
def visualize_results(acc, cm_df, feat_imp):
    print("Creating and saving visualizations...")
    plt.figure(figsize=(14,10))
    gs = plt.GridSpec(2,2, height_ratios=[1,2])

    # accuracy
    ax0 = plt.subplot(gs[0,0])
    target = 0.40
    baseline = 1/3
    ax0.bar(['Model Accuracy','Target(40%)','Random(1/3)'], [acc, target, baseline], color=['#2ecc71' if acc>=target else '#f39c12','#3498db','#95a5a6'])
    ax0.set_ylim(0,1)
    ax0.set_title('Model Performance vs Target')
    for p in ax0.patches:
        ax0.text(p.get_x()+p.get_width()/2, p.get_height()+0.02, f"{p.get_height():.1%}", ha='center')

    # confmatvar #as of now its correctly classifying a good number in each of the 3 groups (yay!)
                            #as shown in the confusionmatrix visualization below 
    ax1 = plt.subplot(gs[0,1])
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='RdYlGn', ax=ax1)
    ax1.set_title('Confusion Matrix')

    # top 15 features
    ax2 = plt.subplot(gs[1,:])
    top = feat_imp.head(15)
    colors = ['#e74c3c' if any(k in f.lower() for k in ['sentiment','expansion','fear','risk','innovation']) else '#3498db' for f in top['feature']]
    ax2.barh(top['feature'][::-1], top['importance'][::-1], color=colors)
    ax2.set_title('Top 15 Feature Importances (red = sentiment-like)')
    plt.tight_layout()
    plt.savefig(RESULT_IMAGE, dpi=200, bbox_inches='tight')
    print(f"Saved visualization to {RESULT_IMAGE}")

# -------------------------
# MAIN
# -------------------------
def main():
    # loading all the data 
    macro = load_macro_data(FRED_API_KEY)
    sentiment = load_sentiment(SENTIMENT_FILE)
    returns = load_sector_data(ETF_FILE)

    #then we made our features (feature engineering) and made our target which is to predict the next month group winer
    features = build_features(returns, macro, sentiment)
    target = create_target(returns, horizon=1)  # predict next-month group winner

    # finally we train & evaluate our RFC pipeline
    model, acc, cm_df, feat_imp = train_and_evaluate(features, target, test_ratio=0.35, top_k_features=20)

    print("\nFinal accuracy: {:.2%}".format(acc))
    print("for testing purposes the saved pipeline is: rfc_pipeline.joblib and visualization:", RESULT_IMAGE)

if __name__ == '__main__':
    main()
