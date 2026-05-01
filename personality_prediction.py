"""
================================================================
Personality Type Prediction Using Machine Learning
BSc Data Science - 2nd Year Project
================================================================
Dataset: Simulated Big Five (OCEAN) personality inventory data
         + behavioral and demographic features
Target : 5-class — Openness, Conscientiousness, Extraversion,
                   Agreeableness, Neuroticism (dominant trait)
Models : Random Forest, Naive Bayes, KNN, MLP Neural Network
================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

np.random.seed(21)
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#9b59b6', '#3498db', '#e74c3c', '#2ecc71', '#f39c12']
TRAITS = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']

# ---------------------------------------------------------------
# 1. DATASET GENERATION (Big Five inventory)
# ---------------------------------------------------------------
def generate_dataset(n=1200):
    d = {}

    # Big Five facet scores (1–5 scale each, 5 facets per trait)
    for trait in ['O','C','E','A','N']:
        for i in range(1, 6):
            d[f'{trait}_q{i}'] = np.random.randint(1, 6, n)

    # Derived trait totals (5–25)
    df = pd.DataFrame(d)
    for trait in ['O','C','E','A','N']:
        cols = [f'{trait}_q{i}' for i in range(1,6)]
        df[f'{trait}_total'] = df[cols].sum(axis=1)

    # Behavioral features
    df['creativity_score']    = np.random.randint(1, 11, n)
    df['risk_taking']         = np.random.randint(1, 6, n)
    df['social_activity']     = np.random.randint(1, 6, n)
    df['goal_setting']        = np.random.randint(1, 6, n)
    df['empathy_score']       = np.random.randint(1, 11, n)
    df['emotional_reactivity']= np.random.randint(1, 6, n)
    df['decision_speed']      = np.random.randint(1, 6, n)  # 1=slow,5=fast
    df['age']                 = np.random.randint(18, 65, n)
    df['gender']              = np.random.choice(['Male','Female','Other'], n, p=[0.47,0.49,0.04])

    # Add noise to totals
    for trait, col in zip(TRAITS, ['O_total','C_total','E_total','A_total','N_total']):
        noise = np.random.normal(0, 1.2, n)
        df[col] = (df[col] + noise).clip(5, 25)

    # Label = dominant trait (highest total) with slight behavioral adjustment
    totals = df[['O_total','C_total','E_total','A_total','N_total']].copy()
    # Add behavioral influence
    totals['O_total'] += df['creativity_score'] * 0.3
    totals['C_total'] += df['goal_setting'] * 0.4
    totals['E_total'] += df['social_activity'] * 0.5
    totals['A_total'] += df['empathy_score'] * 0.25
    totals['N_total'] += df['emotional_reactivity'] * 0.5

    trait_cols = ['O_total','C_total','E_total','A_total','N_total']
    df['dominant_trait'] = totals[trait_cols].idxmax(axis=1).map({
        'O_total':'Openness','C_total':'Conscientiousness',
        'E_total':'Extraversion','A_total':'Agreeableness','N_total':'Neuroticism'
    })

    return df

# ---------------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------------
def explore_and_visualise(df):
    print("\n" + "="*60)
    print("       DATASET OVERVIEW")
    print("="*60)
    print(f"Shape: {df.shape}")
    print("\nClass distribution:\n", df['dominant_trait'].value_counts())
    print("\nDescriptive stats (trait totals):\n",
          df[['O_total','C_total','E_total','A_total','N_total']].describe().round(2))

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Personality Type Prediction (Big Five) – EDA', fontsize=14, fontweight='bold')

    # Class distribution
    counts = df['dominant_trait'].value_counts()[TRAITS]
    axes[0,0].bar(TRAITS, counts.values, color=COLORS, edgecolor='white')
    axes[0,0].set_title('Dominant Trait Distribution', fontweight='bold')
    axes[0,0].set_xticklabels([t[:5] for t in TRAITS])
    for i, v in enumerate(counts.values):
        axes[0,0].text(i, v+3, str(v), ha='center', fontweight='bold')

    # Radar / Trait score violin
    trait_cols = ['O_total','C_total','E_total','A_total','N_total']
    df_melt = df[trait_cols + ['dominant_trait']].melt(
        id_vars='dominant_trait', var_name='Trait', value_name='Score')
    df_melt['Trait'] = df_melt['Trait'].map({
        'O_total':'Open.','C_total':'Consc.','E_total':'Extra.',
        'A_total':'Agree.','N_total':'Neuro.'})
    sns.boxplot(data=df_melt, x='Trait', y='Score', hue='dominant_trait',
                hue_order=TRAITS, palette=dict(zip(TRAITS, COLORS)),
                ax=axes[0,1], fliersize=2)
    axes[0,1].set_title('Trait Scores by Dominant Personality', fontweight='bold')
    axes[0,1].legend(fontsize=7, loc='upper right')

    # Creativity vs Openness
    axes[0,2].scatter(df['creativity_score'], df['O_total'],
                      c=[COLORS[TRAITS.index(t)] for t in df['dominant_trait']],
                      alpha=0.4, s=18)
    axes[0,2].set_title('Creativity vs Openness Score', fontweight='bold')
    axes[0,2].set_xlabel('Creativity Score'); axes[0,2].set_ylabel('Openness Total')
    patches = [plt.Line2D([0],[0],marker='o',color='w',markerfacecolor=COLORS[i],
               markersize=8,label=TRAITS[i]) for i in range(5)]
    axes[0,2].legend(handles=patches, fontsize=7)

    # Correlation heatmap of trait totals + behavioral
    feat_cols = trait_cols + ['creativity_score','risk_taking','social_activity',
                               'goal_setting','empathy_score','emotional_reactivity']
    corr = df[feat_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.1f', cmap='coolwarm',
                ax=axes[1,0], annot_kws={'size':6}, linewidths=0.4)
    axes[1,0].set_title('Feature Correlation Matrix', fontweight='bold')

    # Social activity vs Extraversion
    sa_means = df.groupby('dominant_trait')['social_activity'].mean()[TRAITS]
    axes[1,1].bar(TRAITS, sa_means.values, color=COLORS, edgecolor='white')
    axes[1,1].set_title('Avg Social Activity by Personality', fontweight='bold')
    axes[1,1].set_xticklabels([t[:5] for t in TRAITS])
    axes[1,1].set_ylabel('Mean Social Activity (1–5)')

    # Age distribution
    df['dominant_trait_cat'] = pd.Categorical(df['dominant_trait'], TRAITS)
    sns.kdeplot(data=df, x='age', hue='dominant_trait_cat',
                palette=dict(zip(TRAITS, COLORS)), fill=True, alpha=0.25, ax=axes[1,2])
    axes[1,2].set_title('Age Distribution by Personality Type', fontweight='bold')

    plt.tight_layout()
    plt.savefig('/home/claude/personality_eda.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[Saved] personality_eda.png")

# ---------------------------------------------------------------
# 3. PREPROCESSING
# ---------------------------------------------------------------
def preprocess(df):
    df2 = df.copy()
    le = LabelEncoder()
    df2['gender_enc'] = le.fit_transform(df2['gender'])
    df2.drop(columns=['gender','dominant_trait_cat'], errors='ignore', inplace=True)
    lmap = {t: i for i, t in enumerate(TRAITS)}
    df2['target'] = df2['dominant_trait'].map(lmap)
    df2.drop(columns=['dominant_trait'], inplace=True)
    X = df2.drop(columns=['target'])
    y = df2['target']
    return X, y, lmap

# ---------------------------------------------------------------
# 4. TRAIN & EVALUATE
# ---------------------------------------------------------------
def train_and_evaluate(X, y, lmap):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=21, stratify=y)

    models = {
        'Random Forest': Pipeline([
            ('sc', StandardScaler()),
            ('clf', RandomForestClassifier(n_estimators=200, max_depth=12, random_state=21))]),
        'Naive Bayes': Pipeline([
            ('sc', StandardScaler()),
            ('clf', GaussianNB())]),
        'K-Nearest Neighbors': Pipeline([
            ('sc', StandardScaler()),
            ('clf', KNeighborsClassifier(n_neighbors=9))]),
        'MLP Neural Network': Pipeline([
            ('sc', StandardScaler()),
            ('clf', MLPClassifier(hidden_layer_sizes=(128,64,32), max_iter=500,
                                   activation='relu', random_state=21))]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=21)
    results = {}

    print("\n" + "="*60)
    print("       MODEL TRAINING & EVALUATION")
    print("="*60)

    for name, model in models.items():
        cv_sc = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
        results[name] = {'model':model,'y_pred':y_pred,'y_proba':y_proba,
                         'accuracy':acc,'auc':auc,'cv_mean':cv_sc.mean(),'cv_std':cv_sc.std()}
        print(f"\n{name}")
        print(f"  CV: {cv_sc.mean():.4f} ± {cv_sc.std():.4f}  |  Test: {acc:.4f}  |  AUC: {auc:.4f}")
        print(classification_report(y_test, y_pred, target_names=TRAITS))

    return results, X_test, y_test

# ---------------------------------------------------------------
# 5. RESULT PLOTS
# ---------------------------------------------------------------
def visualise_results(results, X_test, y_test, X):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Personality Prediction — Model Results', fontsize=14, fontweight='bold')

    names = list(results.keys())
    accs  = [results[n]['accuracy'] for n in names]
    aucs  = [results[n]['auc']      for n in names]
    cvs   = [results[n]['cv_mean']  for n in names]

    x = np.arange(len(names)); w = 0.28
    axes[0,0].bar(x-w, accs, w, label='Test Acc', color='#3498db')
    axes[0,0].bar(x,   aucs, w, label='AUC-OvR',  color='#e74c3c')
    axes[0,0].bar(x+w, cvs,  w, label='CV Acc',   color='#2ecc71')
    axes[0,0].set_xticks(x)
    axes[0,0].set_xticklabels([n.replace(' ','\n') for n in names], fontsize=9)
    axes[0,0].set_ylim(0.3, 1.0)
    axes[0,0].set_title('Model Comparison', fontweight='bold')
    axes[0,0].legend(fontsize=9)

    best_name = max(results, key=lambda k: results[k]['accuracy'])
    best = results[best_name]
    cm = confusion_matrix(y_test, best['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Purples',
                xticklabels=[t[:4] for t in TRAITS],
                yticklabels=[t[:4] for t in TRAITS], ax=axes[0,1])
    axes[0,1].set_title(f'Confusion Matrix — {best_name}', fontweight='bold')
    axes[0,1].set_ylabel('Actual'); axes[0,1].set_xlabel('Predicted')

    n_cls = 5
    y_bin = label_binarize(y_test, classes=range(n_cls))
    for i, (lbl, col) in enumerate(zip(TRAITS, COLORS)):
        fpr, tpr, _ = roc_curve(y_bin[:,i], best['y_proba'][:,i])
        axes[1,0].plot(fpr, tpr, color=col, lw=2,
                       label=f'{lbl[:5]} ({roc_auc_score(y_bin[:,i], best["y_proba"][:,i]):.2f})')
    axes[1,0].plot([0,1],[0,1],'--',color='grey')
    axes[1,0].set_title(f'ROC Curves — {best_name}', fontweight='bold')
    axes[1,0].set_xlabel('FPR'); axes[1,0].set_ylabel('TPR')
    axes[1,0].legend(fontsize=9)

    rf_clf = results['Random Forest']['model'].named_steps['clf']
    fi = pd.Series(rf_clf.feature_importances_, index=X.columns).sort_values(ascending=True)
    fi.tail(12).plot(kind='barh', ax=axes[1,1], color='#9b59b6')
    axes[1,1].set_title('Top 12 Feature Importances (Random Forest)', fontweight='bold')

    plt.tight_layout()
    plt.savefig('/home/claude/personality_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n[Saved] personality_results.png")
    print(f"\n BEST MODEL: {best_name} | Acc: {best['accuracy']:.4f} | AUC: {best['auc']:.4f}")

# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
if __name__ == '__main__':
    print("\n============================================")
    print("  PERSONALITY TYPE PREDICTION (BIG FIVE)")
    print("============================================")
    df = generate_dataset(1200)
    explore_and_visualise(df)
    X, y, lmap = preprocess(df)
    results, X_test, y_test = train_and_evaluate(X, y, lmap)
    visualise_results(results, X_test, y_test, X)
    print("\n[Done] All outputs saved.")
