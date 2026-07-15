import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from sklearn.impute import KNNImputer, SimpleImputer
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV


# ==========================================
# 1. VERİ SETİNİ YÜKLEME VE ÖZNİTELİK SEÇİMİ
# ==========================================
print("Geliştirilmiş veri seti yükleniyor...")
df = pd.read_csv('galatasaray_matches_engineered.csv')

df = df[df['Result'] != 'D']
df['Result'] = df['Result'].map({'W': 1, 'L': 0})

# Modelin kullanacağı net sinyalleri seçiyoruz
X = df[['Venue', 'Opponent_Difficulty', 'Poss', 'Recent_Win_Rate_3',
        'Recent_Win_Rate_5', 'Recent_Loss_Rate_5', 'Days_Since_Last_Match']]
y = df['Result']

# Sayısal ve Kategorik Sütunları Ayırma
numeric_features = ['Poss', 'Recent_Win_Rate_3', 'Recent_Win_Rate_5', 'Recent_Loss_Rate_5', 'Days_Since_Last_Match']
categorical_features = ['Venue', 'Opponent_Difficulty']



# ==========================================
# 2. VERİ SIZINTISINI (DATA LEAKAGE) ÖNLEME
# ==========================================
leakage_and_meta = [
    'Date', 'Time', 'Round', 'Day', 'GF', 'GA',
    'Attendance', 'Captain', 'Formation', 'Opp Formation',
    'Referee', 'Match Report', 'Notes'
]
df = df.drop(columns=[col for col in leakage_and_meta if col in df.columns], errors='ignore')

# Eski maçlardaki yapay 50 oranlarını Null (NaN) yapıyoruz
if 'Poss' in df.columns:
    df['Poss'] = df['Poss'].replace([50, 50.0], np.nan)

X = df.drop(columns=['Result'])
y = df['Result']

# Sınıf dengesizliği oranını hesaplama (XGBoost scale_pos_weight için)
# scale_pos_weight = toplam_negatif_sinif / toplam_pozitif_sinif
num_neg = np.sum(y == 0)
num_pos = np.sum(y == 1)
estimated_scale_weight = num_neg / num_pos

# Sayısal ve Kategorik Sütunları Tespit Etme
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object', 'category', 'str']).columns.tolist()

# Train-Test Ayrımı (%80 Eğitim, %20 Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# 3. VERİ ÖN İŞLEME (PREPROCESSING) MİMARİSİ

numeric_transformer = ImbPipeline(steps=[
    ('imputer', KNNImputer(n_neighbors=5)),
    ('scaler', StandardScaler())
])

categorical_transformer = ImbPipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])


# 4. İSTENEN MODELLER VE PARAMETRELER

# sınıf ağırlıklandırma (class_weight / scale_pos_weight) kullanıyoruz.
models = {
    'Random Forest': {
        'model': ImbPipeline([
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
        ]),
        'params': {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [5, 10, None],
            'classifier__min_samples_split': [2, 5]
        }
    },
    'SVM': {
        'model': ImbPipeline([
            ('preprocessor', preprocessor),
            # SVC olasılık üretebilsin ve dengeli ağırlık kullansın diye CalibratedClassifierCV içine gömüyoruz
            ('classifier', CalibratedClassifierCV(SVC(random_state=42, class_weight='balanced'), ensemble=False))
        ]),
        'params': {
            'classifier__estimator__C': [0.1, 1, 10],
            'classifier__estimator__kernel': ['linear', 'rbf']
        }
    },
    'XGBoost': {
        'model': ImbPipeline([
            ('preprocessor', preprocessor),
            ('classifier', XGBClassifier(random_state=42, eval_metric='logloss', scale_pos_weight=estimated_scale_weight))
        ]),
        'params': {
            'classifier__n_estimators': [50, 100, 150],
            'classifier__max_depth': [3, 5, 7],
            'classifier__learning_rate': [0.01, 0.1, 0.2]
        }
    }
}

best_models = {}
results = {}


# 5. MODEL EĞİTİMİ VE SEÇİMİ

for name, config in models.items():
    print(f"\n--- {name} Modeli Eğitiliyor (GridSearchCV) ---")

    # Akademik doğruluk için makro F1 skorunu optimize ediyoruz
    search = GridSearchCV(config['model'], config['params'], cv=5, scoring='f1_macro', n_jobs=-1)
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    best_models[name] = best_model

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]


    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')
    auc = roc_auc_score(y_test, y_proba)

    results[name] = {'F1-Score': f1, 'y_pred': y_pred}

    print(f"En İyi Hiperparametreler: {search.best_params_}")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score (Macro): {f1:.4f}")
    print(f"AUC-ROC: {auc:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=['Loss (0)', 'Win (1)']))




# 6. EN İYİ MODELİN GRAFİKLERİNİ KAYDETME

best_model_name = max(results, key=lambda k: results[k]['F1-Score'])
print(f"\n[BİLGİ] Makale için en iyi model ({best_model_name}) grafikleri kaydediliyor...")

# Grafik 1: Karmaşıklık Matrisi (Confusion Matrix)
cm = confusion_matrix(y_test, results[best_model_name]['y_pred'])
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Loss (0)', 'Win (1)'],
            yticklabels=['Loss (0)', 'Win (1)'])
plt.title(f'Confusion Matrix - {best_model_name}', fontsize=14)
plt.ylabel('Gerçek Sonuç (Actual Outcome)', fontsize=12)
plt.xlabel('Tahmin Edilen Sonuç (Predicted Outcome)', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix_best.png', dpi=300)
plt.close()

# Grafik 2: Öznitelik Önemi (Feature Importance - En iyi model RF veya XGBoost ise çizdirilir)
if best_model_name in ['Random Forest', 'XGBoost']:
    model_obj = best_models[best_model_name]
    classifier = model_obj.named_steps['classifier']
    cat_encoder = model_obj.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
    cat_features = cat_encoder.get_feature_names_out(categorical_features).tolist()
    all_features = numeric_features + cat_features

    importances = classifier.feature_importances_
    indices = np.argsort(importances)[::-1][:10]

    plt.figure(figsize=(10, 6))
    plt.title(f'{best_model_name} Feature Importance (Top 10)', fontsize=14)
    plt.bar(range(10), importances[indices], color='darkblue', align='center')
    plt.xticks(range(10), [all_features[i] for i in indices], rotation=45, ha='right')
    plt.xlim([-1, 10])
    plt.ylabel('Öznitelik Skoru', fontsize=12)
    plt.tight_layout()
    plt.savefig('feature_importance_best.png', dpi=300)
    plt.close()
    print("[BİLGİ] Öznitelik önemi grafiği başarıyla kaydedildi.")