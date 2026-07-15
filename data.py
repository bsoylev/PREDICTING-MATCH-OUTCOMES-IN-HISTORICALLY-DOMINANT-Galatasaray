import pandas as pd
import numpy as np

# 1. Orijinal veri setini yükleme
print("Orijinal veri seti yükleniyor...")
try:
    df = pd.read_csv('galatasaray_matches_sorted.csv')
except FileNotFoundError:
    print("Hata: 'galatasaray_matches_sorted.csv' dosyası bulunamadı. Lütfen bu kodun, veri setinin olduğu klasörde çalıştığından emin ol.")
    exit()

# 2. Temizlik ve Zaman Sıralaması
df_clean = df.dropna(subset=['Result']).copy()
df_clean['Result_str'] = df_clean['Result'].astype(str).str[0].map({'W': 'Win', 'D': 'Draw', 'L': 'Loss'})

# Zamana dayalı lag (geçmiş) özelliklerinin doğru hesaplanması için tarihe göre sıralıyoruz
df_clean['Date'] = pd.to_datetime(df_clean['Date'])
df_clean = df_clean.sort_values('Date').reset_index(drop=True)

# 3. Öznitelik Mühendisliği (Feature Engineering)
df_clean['Is_Win'] = (df_clean['Result_str'] == 'Win').astype(int)
df_clean['Is_Loss'] = (df_clean['Result_str'] == 'Loss').astype(int)

# Veri sızıntısını (Data Leakage) önlemek için shift(1) ile geçmiş maçları hesaplıyoruz
df_clean['Recent_Win_Rate_3'] = df_clean['Is_Win'].shift(1).rolling(window=3, min_periods=1).mean()
df_clean['Recent_Win_Rate_5'] = df_clean['Is_Win'].shift(1).rolling(window=5, min_periods=1).mean()
df_clean['Recent_Loss_Rate_5'] = df_clean['Is_Loss'].shift(1).rolling(window=5, min_periods=1).mean()

# İlk maçlar için boş kalan yerleri mantıksal başlangıç değerleriyle dolduruyoruz
df_clean['Recent_Win_Rate_3'] = df_clean['Recent_Win_Rate_3'].fillna(0.5)
df_clean['Recent_Win_Rate_5'] = df_clean['Recent_Win_Rate_5'].fillna(0.5)
df_clean['Recent_Loss_Rate_5'] = df_clean['Recent_Loss_Rate_5'].fillna(0.2)

# Rakip zorluk seviyesini gruplama (Ezberlemeyi önlemek için)
big_teams = ['Fenerbahçe', 'Beşiktaş', 'Trabzonspor', 'Başakşehir']
df_clean['Opponent_Difficulty'] = df_clean['Opponent'].apply(lambda x: 'Big_Rival' if x in big_teams else 'Other_Team')

# Dinlenme gününü hesaplama (Maksimum rutin dışı süreleri 21 günle sınırlıyoruz)
df_clean['Days_Since_Last_Match'] = df_clean['Date'].diff().dt.days
df_clean['Days_Since_Last_Match'] = df_clean['Days_Since_Last_Match'].fillna(7)
df_clean['Days_Since_Last_Match'] = df_clean['Days_Since_Last_Match'].apply(lambda x: 21 if x > 21 else x)

# 4. Makale için gerekli optimize sütunları seçme ve kaydetme
columns_to_keep = [
    'Date', 'Venue', 'Opponent', 'Opponent_Difficulty', 'Poss',
    'Recent_Win_Rate_3', 'Recent_Win_Rate_5', 'Recent_Loss_Rate_5',
    'Days_Since_Last_Match', 'Result'
]
df_new = df_clean[columns_to_keep].copy()

# Yeni dosyayı diske yazma
df_new.to_csv('galatasaray_matches_engineered.csv', index=False)
