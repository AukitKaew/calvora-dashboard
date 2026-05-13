"""
ml_pipeline.py — Calvora AI Marketing Analytics
Preprocessing + Unsupervised + Supervised ML pipeline

============================================================
NOTE ON DATA STRUCTURE & TARGET SELECTION
============================================================
Survey design: ผู้ตอบที่ตอบ "ไม่เคยได้ยิน Calvora" (aware=0, n=17)
ถูก skip ไปทุก section ถัดไป → ทุก feature (age, gender, attr, ฯลฯ)
เป็น NaN หมด ทำให้ใช้ calvora_aware_bin เป็น target ไม่ได้
(model จะ learn จาก NaN pattern แทน feature จริง → Accuracy 100%)

แนวทางแก้ที่ถูกต้อง:
  1. Unsupervised → ใช้ทุก 141 rows (impute NaN ด้วย 0 / median)
  2. Supervised Classification → target = high_connector_bin
     (รู้จัก sub-brand ≥ median ไหม?) วัดบน aware group 124 rows
     ซึ่งมี features ครบทุกคน
  3. Supervised Regression → target = tagline_resonance_score (1-5)
     ก็อยู่ใน aware group เช่นกัน

TARGET DEFINITIONS:
  high_connector_bin: รู้จัก sub-brand ≥ median (2 brands) → 1, น้อยกว่า → 0
    Business meaning: ผู้บริโภครู้จัก Calvora AND เชื่อมต่อกับ portfolio ได้
    → ใช้ทำนาย "ใครจะกลายเป็น Brand Loyalist ได้?"

  tagline_resonance_score: 1-5 (Regression)
    Business meaning: ทำนายว่าผู้บริโภคจะ resonate กับ corporate tagline แค่ไหน
============================================================
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import (RandomForestClassifier, IsolationForest,
                              GradientBoostingClassifier,
                              GradientBoostingRegressor, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             roc_curve, mean_squared_error, r2_score, mean_absolute_error)
import warnings
warnings.filterwarnings('ignore')

# 
# CONSTANTS
# 
LIKERT_MAP = {
    'มีผลมากที่สุด': 5,
    'มีผลมาก': 4,
    'มีผลปานกลาง': 3,
    'ปานกลาง': 3,
    'มีผลน้อย': 2,
    'ไม่มีผล': 1,
}

# Features ใช้ใน Unsupervised (ทุก 141 rows, impute NaN=0 สำหรับ group ที่ skip)
UNSUPERVISED_FEATURES = [
    'age_num', 'gender_num',
    'attr_quality_num', 'attr_taste_num', 'attr_variety_num',
    'attr_texture_num', 'attr_health_num',
    'quality_mindset', 'taste_mindset',
    'calvora_aware_bin',           # 1=เคยได้ยิน, 0=ไม่เคย (safe ใน unsupervised)
    'product_known_count',
    'product_tried_count',
    'loyalty_index',
    'brand_attribution_score',     # total sub-brands correctly attributed
    'engagement_depth',
    'ebisen_known_bin',
    'ebisen_tried',
    'tagline_aware_bin',
    'tagline_resonance_num',
]

# Features ใช้ใน Supervised (aware group 124 rows เท่านั้น, ไม่มี leakage)
#  ตัดออก: product_known_count, product_tried_count, engagement_depth,
#            brand_attribution_score, loyalty_index, calvora_aware_bin
#   เพราะ aware=0 ทุกคนมีค่า=0 พอดี (leakage จาก survey skip logic)
#  ตัดออก: tagline_aware_bin (aware=0 มีค่า=0 ทั้งหมด)
#  คงไว้: attr_*, age_num, gender_num, ebisen_known_bin, ebisen_tried
SUPERVISED_FEATURES = [
    'age_num', 'gender_num',
    'attr_quality_num', 'attr_taste_num', 'attr_variety_num',
    'attr_texture_num', 'attr_health_num',
    'quality_mindset', 'taste_mindset',
    'ebisen_tried', 'ebisen_known_bin',
    'tagline_resonance_num',    # ใช้ใน classification เท่านั้น (predict high_connector_bin)
]

# Feature set สำหรับ Regression — ตัด tagline_resonance_num ออก (เป็น target เอง)
REGRESSION_FEATURES = [
    'age_num', 'gender_num',
    'attr_quality_num', 'attr_taste_num', 'attr_variety_num',
    'attr_texture_num', 'attr_health_num',
    'quality_mindset', 'taste_mindset',
    'ebisen_tried', 'ebisen_known_bin',
]

# 
# 1. LOAD & CLEAN DATA
# 
def load_and_clean(path='data.xlsx'):
    df = pd.read_excel(path, sheet_name='4', header=1)
    df = df.copy()

    col_map = {
        df.columns[0]:  'timestamp',
        df.columns[1]:  'calvora_aware',
        df.columns[2]:  'calvora_recall_text',
        df.columns[3]:  'image_association',
        df.columns[4]:  'products_known',
        df.columns[5]:  'products_tried',
        df.columns[6]:  'attr_quality',
        df.columns[7]:  'attr_taste',
        df.columns[8]:  'attr_variety',
        df.columns[9]:  'attr_texture',
        df.columns[10]: 'attr_health',
        df.columns[11]: 'snack_moment',
        df.columns[12]: 'brand_calvora',
        df.columns[13]: 'brand_ebinari',
        df.columns[14]: 'brand_ebinari_x',
        df.columns[15]: 'brand_hanaro',
        df.columns[16]: 'brand_backs',
        df.columns[17]: 'brand_puffmori',
        df.columns[18]: 'brand_jomona',
        df.columns[19]: 'brand_bibipop',
        df.columns[20]: 'brand_snackback',
        df.columns[21]: 'brand_veggiesnap',
        df.columns[22]: 'brand_frutra',
        df.columns[23]: 'calvora_strengths',
        df.columns[24]: 'tagline_aware',
        df.columns[25]: 'tagline_interpretation',
        df.columns[26]: 'tagline_resonance_score',
        df.columns[27]: 'nature_trust_factors',
        df.columns[28]: 'natural_brand_recall',
        df.columns[29]: 'ebisen_known',
        df.columns[30]: 'ebisen_flavors_tried',
        df.columns[31]: 'ebisen_reason',
        df.columns[32]: 'ebisen_shrimp_belief',
        df.columns[33]: 'ebisen_shrimp_reason',
        df.columns[34]: 'ebisen_new_flavor_try',
        df.columns[35]: 'ebisen_new_flavor_want',
        df.columns[36]: 'ebisen_not_tried_reason',
        df.columns[37]: 'ebisen_shrimp_belief2',
        df.columns[38]: 'ebisen_shrimp_reason2',
        df.columns[39]: 'ebisen_intense_try',
        df.columns[40]: 'ebisen_intense_flavor',
        df.columns[41]: 'ebisen_intense_reason',
        df.columns[42]: 'ebisen_intense_occasion',
        df.columns[43]: 'ebisen_not_try_reason',
        df.columns[44]: 'age',
        df.columns[45]: 'gender',
    }
    df = df.rename(columns=col_map)
    df = df.dropna(how='all')

    #  Binary: Calvora awareness (Q1 — ทุก 141 คนตอบ) 
    df['calvora_aware_bin'] = (df['calvora_aware'] == 'เคย').astype(int)
    df['tagline_aware_bin'] = (df['tagline_aware'] == 'รู้').fillna(False).astype(int)

    #  Likert scores (NaN → 0 สำหรับ aware=0 group ที่ skip section นี้) 
    for col in ['attr_quality', 'attr_taste', 'attr_variety', 'attr_texture', 'attr_health']:
        df[col + '_num'] = df[col].map(LIKERT_MAP).fillna(0)

    #  Brand attribution bins (sub-brands 13-22, ไม่รวม col12=Calvora เอง) 
    # brand_calvora_bin ตัดออก — คนรู้จัก Calvora ทุกคนตอบว่า "ใช่" = perfect predictor
    sub_brand_cols = [
        'brand_ebinari', 'brand_ebinari_x', 'brand_hanaro', 'brand_backs',
        'brand_puffmori', 'brand_jomona', 'brand_bibipop',
        'brand_snackback', 'brand_veggiesnap', 'brand_frutra',
    ]
    for col in sub_brand_cols:
        df[col + '_bin'] = (df[col] == 'ใช่ เป็นของ Calvora').fillna(False).astype(int)

    #  brand_calvora_bin ยังต้องมีไว้สำหรับ EDA/dashboard แต่ไม่ใช้เป็น feature 
    df['brand_calvora_bin'] = (df['brand_calvora'] == 'ใช่ เป็นของ Calvora').fillna(False).astype(int)

    #  Engineered features 
    def count_items(val):
        if pd.isna(val):
            return 0
        return len([x.strip() for x in str(val).split(',') if x.strip()])

    df['product_known_count'] = df['products_known'].apply(count_items)
    df['product_tried_count'] = df['products_tried'].apply(count_items)
    df['loyalty_index'] = np.where(
        df['product_known_count'] > 0,
        df['product_tried_count'] / df['product_known_count'], 0)

    # Sub-brand attribution score (10 sub-brands, ไม่รวม Calvora brand name เอง)
    df['brand_attribution_score'] = df[[c + '_bin' for c in sub_brand_cols]].sum(axis=1)
    df['engagement_depth'] = (df['product_known_count'] + df['product_tried_count']) / 2
    df['quality_mindset'] = (df['attr_quality_num'] + df['attr_health_num']) / 2
    df['taste_mindset'] = (df['attr_taste_num'] + df['attr_variety_num'] + df['attr_texture_num']) / 3

    # Ebisen
    df['ebisen_tried']     = (df['ebisen_known'] == 'รู้จัก และเคยทาน').fillna(False).astype(int)
    df['ebisen_known_bin'] = (df['ebisen_known'] != 'ไม่รู้จักเลย').fillna(False).astype(int)

    # Tagline resonance
    df['tagline_resonance_num'] = pd.to_numeric(
        df['tagline_resonance_score'], errors='coerce').fillna(0)
    # สำหรับ aware group ให้ impute ด้วย median ของ aware group แทน 0
    aware_median = df.loc[df['calvora_aware_bin'] == 1, 'tagline_resonance_num'].median()
    df.loc[df['calvora_aware_bin'] == 1, 'tagline_resonance_num'] = \
        df.loc[df['calvora_aware_bin'] == 1, 'tagline_resonance_num'].replace(0, aware_median)

    # Demographics
    age_map = {'ต่ำกว่า 20ปี': 1, '20-29ปี': 2, '30-39ปี': 3, '40-49ปี': 4, '50ปี ขึ้นไป': 5}
    df['age_num'] = df['age'].map(age_map).fillna(0)  # 0 = not answered (aware=0 group)
    gender_map = {'ชาย': 0, 'หญิง': 1, 'LGBTQ+': 2}
    df['gender_num'] = df['gender'].map(gender_map).fillna(-1)  # -1 = not answered

    #  Supervised TARGET 
    # high_connector_bin: รู้จัก sub-brand ≥ median (2 brands) หรือไม่
    # คำนวณบน aware group เท่านั้น (aware=0 จะเป็น NaN → drop ตอน supervised)
    sub_brand_median = df.loc[df['calvora_aware_bin'] == 1, 'brand_attribution_score'].median()
    df['high_connector_bin'] = np.where(
        df['calvora_aware_bin'] == 1,
        (df['brand_attribution_score'] >= sub_brand_median).astype(int),
        np.nan  # aware=0 → ไม่ใช้ใน supervised
    )

    return df


# 
# 2. UNSUPERVISED LEARNING
# 
def run_unsupervised(df):
    from sklearn.metrics import silhouette_score

    X = df[UNSUPERVISED_FEATURES].copy().fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    results = {}
    results['desc_stats']   = df[UNSUPERVISED_FEATURES].fillna(0).describe()
    results['corr_matrix']  = df[UNSUPERVISED_FEATURES].fillna(0).corr()

    #  Elbow + Silhouette 
    inertias, silhouettes = [], []
    k_range = range(2, 8)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
    results['elbow'] = {'k': list(k_range), 'inertia': inertias, 'silhouette': silhouettes}

    #  K-Means k=4 (business-meaningful: 4 personas) 
    km4 = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_labels = km4.fit_predict(X_scaled)
    df = df.copy()
    df['cluster'] = cluster_labels
    results['kmeans_labels']   = cluster_labels
    results['silhouette_best'] = round(silhouette_score(X_scaled, cluster_labels), 4)

    #  DBSCAN 
    dbscan = DBSCAN(eps=2.5, min_samples=5)
    db_labels = dbscan.fit_predict(X_scaled)
    df['dbscan_label'] = db_labels
    results['dbscan_labels']     = db_labels
    results['dbscan_n_clusters'] = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    results['dbscan_noise']      = int(np.sum(db_labels == -1))

    #  PCA (2D) 
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    results['pca_2d']      = X_pca
    results['pca_variance'] = pca.explained_variance_ratio_
    results['pca_loadings'] = pd.DataFrame(
        pca.components_.T, index=UNSUPERVISED_FEATURES, columns=['PC1', 'PC2'])

    pca_full = PCA(random_state=42)
    pca_full.fit(X_scaled)
    results['pca_cumvar'] = np.cumsum(pca_full.explained_variance_ratio_)

    #  t-SNE (2D) 
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(df) - 1))
    results['tsne_2d'] = tsne.fit_transform(X_scaled)

    #  Isolation Forest 
    iso = IsolationForest(contamination=0.05, random_state=42)
    anomaly_labels = iso.fit_predict(X_scaled)
    df['anomaly']       = anomaly_labels
    df['anomaly_score'] = iso.score_samples(X_scaled)
    results['anomaly_labels'] = anomaly_labels
    results['anomaly_scores'] = iso.score_samples(X_scaled)
    results['n_anomalies']    = int(np.sum(anomaly_labels == -1))

    #  Cluster profiles & Segment names 
    cluster_profile = df.groupby('cluster')[UNSUPERVISED_FEATURES].mean()
    results['cluster_profile'] = cluster_profile

    #  Assign segment names based on cluster profile 
    # rank: loyal (high awareness+tried), enthusiast (high tried, low health),
    #       health (high health), casual (low engagement)
    seg_scores = {}
    for c in range(4):
        p = cluster_profile.loc[c]
        seg_scores[c] = {
            'loyalist':   p.get('calvora_aware_bin', 0) * p.get('product_tried_count', 0),
            'enthusiast': p.get('product_tried_count', 0) * (1 - p.get('attr_health_num', 3) / 5),
            'health':     p.get('attr_health_num', 0),
            'casual':     1 / (p.get('engagement_depth', 0.1) + 0.1),
        }

    assigned = {}
    used = set()
    persona_priority = ['loyalist', 'casual', 'health', 'enthusiast']
    cluster_order = sorted(range(4),
                           key=lambda c: -cluster_profile.loc[c, 'engagement_depth'])
    persona_defs = {
        'loyalist':   ('Brand Loyalist',     '', '#1D9E75'),
        'enthusiast': ('Product Enthusiast', '', '#7F77DD'),
        'health':     ('Health Conscious',   '', '#D85A30'),
        'casual':     ('Casual Snacker',     '', '#378ADD'),
    }
    for c in cluster_order:
        best = max(
            [p for p in persona_priority if p not in used],
            key=lambda p: seg_scores[c][p])
        used.add(best)
        assigned[c] = best

    SEGMENT_NAMES  = {c: persona_defs[p][0] for c, p in assigned.items()}
    SEGMENT_ICONS  = {c: persona_defs[p][1] for c, p in assigned.items()}
    SEGMENT_COLORS = {c: persona_defs[p][2] for c, p in assigned.items()}
    results['segment_names']  = SEGMENT_NAMES
    results['segment_icons']  = SEGMENT_ICONS
    results['segment_colors'] = SEGMENT_COLORS

    results['df_with_clusters'] = df
    results['feature_names']    = UNSUPERVISED_FEATURES
    results['X_scaled']         = X_scaled
    return results


# 
# 3. SUPERVISED LEARNING
# 
def run_supervised(df):
    """
    ใช้เฉพาะ aware group (calvora_aware_bin=1, n=124)
    Target: high_connector_bin — ผู้บริโภครู้จัก sub-brand ≥ median ไหม?
    Features: demographic + attribute preferences + ebisen engagement
    (ไม่มี leakage เพราะตัด product_count, brand_attribution, engagement_depth ออก)
    """
    from imblearn.over_sampling import SMOTE

    # กรอง aware group เท่านั้น
    df_aware = df[df['calvora_aware_bin'] == 1].copy()

    X = df_aware[SUPERVISED_FEATURES].fillna(df_aware[SUPERVISED_FEATURES].median())
    y_class = df_aware['high_connector_bin'].fillna(0).astype(int)
    y_reg   = df_aware['tagline_resonance_num'].fillna(
        df_aware['tagline_resonance_num'].median())

    results = {}

    #  Classification: high_connector_bin 
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_class, test_size=0.2, random_state=42, stratify=y_class)

    # SMOTE บน train set เท่านั้น (class: 42 vs 82 → imbalance ปานกลาง)
    n_minority = int(y_tr.sum()) if y_tr.sum() < len(y_tr) - y_tr.sum() else len(y_tr) - int(y_tr.sum())
    k_neighbors = min(5, n_minority - 1)
    if k_neighbors >= 1:
        smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
        X_tr_sm, y_tr_sm = smote.fit_resample(X_tr, y_tr)
    else:
        X_tr_sm, y_tr_sm = X_tr, y_tr

    scaler = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr_sm)
    X_te_s  = scaler.transform(X_te)
    X_all_s = scaler.transform(X)

    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight='balanced'),
        'XGBoost (GBM)': GradientBoostingClassifier(
            n_estimators=100, random_state=42),
        'Logistic Reg.': LogisticRegression(
            random_state=42, max_iter=1000, class_weight='balanced'),
        'SVM': SVC(
            probability=True, random_state=42, class_weight='balanced'),
        'KNN': KNeighborsClassifier(n_neighbors=5),
    }

    model_results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_f1, best_model_name, best_model = -1, None, None

    for name, clf in models.items():
        needs_scaling = name in ('Logistic Reg.', 'SVM', 'KNN')

        if needs_scaling:
            clf.fit(X_tr_s, y_tr_sm)
            y_pred = clf.predict(X_te_s)
            y_prob = clf.predict_proba(X_te_s)[:, 1]
            cv_scores = cross_val_score(clf, X_all_s, y_class, cv=cv, scoring='f1_macro')
        else:
            clf.fit(X_tr_sm, y_tr_sm)
            y_pred = clf.predict(X_te)
            y_prob = clf.predict_proba(X_te)[:, 1]
            cv_scores = cross_val_score(clf, X, y_class, cv=cv, scoring='f1_macro')

        acc  = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred, zero_division=0)
        rec  = recall_score(y_te, y_pred, zero_division=0)
        f1   = f1_score(y_te, y_pred, zero_division=0)
        try:
            auc = roc_auc_score(y_te, y_prob)
        except Exception:
            auc = 0.5
        fpr, tpr, _ = roc_curve(y_te, y_prob)
        cm = confusion_matrix(y_te, y_pred)

        model_results[name] = {
            'accuracy':   round(acc, 4),
            'precision':  round(prec, 4),
            'recall':     round(rec, 4),
            'f1':         round(f1, 4),
            'auc':        round(auc, 4),
            'cv_f1_mean': round(cv_scores.mean(), 4),
            'cv_f1_std':  round(cv_scores.std(), 4),
            'fpr': fpr,
            'tpr': tpr,
            'cm':  cm,
            'model': clf,
        }
        if f1 > best_f1:
            best_f1, best_model_name, best_model = f1, name, clf

    results['classification']       = model_results
    results['best_model_name']      = best_model_name
    results['best_model']           = best_model
    results['best_model_scaled']    = best_model_name in ('Logistic Reg.', 'SVM', 'KNN')
    results['scaler']               = scaler
    results['X_test']               = X_te
    results['y_test']               = y_te
    results['target_description']   = (
        'high_connector_bin: ผู้บริโภครู้จัก sub-brand ≥ 2 ยี่ห้อ (median) '
        'ทำนายจาก demographic + attribute preference + ebisen engagement'
    )

    # Feature importance (Random Forest)
    rf_model = model_results['Random Forest']['model']
    importances = pd.Series(
        rf_model.feature_importances_, index=SUPERVISED_FEATURES
    ).sort_values(ascending=True)
    results['feature_importance'] = importances

    #  Regression: tagline_resonance_score 
    # ใช้ REGRESSION_FEATURES (ไม่มี tagline_resonance_num — เป็น target เอง)
    X_reg = df_aware[REGRESSION_FEATURES].fillna(df_aware[REGRESSION_FEATURES].median())
    X_rtr, X_rte, y_rtr, y_rte = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42)
    scaler_r = StandardScaler()
    X_rtr_s  = scaler_r.fit_transform(X_rtr)
    X_rte_s  = scaler_r.transform(X_rte)

    reg_models = {
        'RF Regressor':     RandomForestRegressor(n_estimators=100, random_state=42),
        'GBM Regressor':    GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Ridge Regression': Ridge(alpha=1.0),
    }
    reg_results = {}
    for name, reg in reg_models.items():
        if name == 'Ridge Regression':
            reg.fit(X_rtr_s, y_rtr)
            y_pred_r = reg.predict(X_rte_s)
        else:
            reg.fit(X_rtr, y_rtr)
            y_pred_r = reg.predict(X_rte)

        reg_results[name] = {
            'rmse': round(np.sqrt(mean_squared_error(y_rte, y_pred_r)), 4),
            'mae':  round(mean_absolute_error(y_rte, y_pred_r), 4),
            'r2':   round(r2_score(y_rte, y_pred_r), 4),
        }
    results['regression'] = reg_results

    return results


# 
# 4. MASTER RUN (cached)
# 
_cache = {}

def get_all_results(path='data.xlsx'):
    global _cache
    if _cache:
        return _cache
    df    = load_and_clean(path)
    unsup = run_unsupervised(df)
    sup   = run_supervised(unsup['df_with_clusters'])
    _cache = {'df': df, 'unsup': unsup, 'sup': sup}
    return _cache
