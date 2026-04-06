import pandas as pd
import numpy as np
import ta
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ------------------------
# 1. LOAD DATA
# ------------------------
df = pd.read_csv("bitcoin.csv")

# Keep required columns
df = df[['timeOpen','priceOpen','priceHigh','priceLow','priceClose','volume']]
df.columns = ['time','open','high','low','close','volume']

# Convert time
df['time'] = pd.to_datetime(df['time'], unit='ms')
df = df.sort_values('time')

# ------------------------
# 2. ADD INDICATORS
# ------------------------
df['rsi'] = ta.momentum.RSIIndicator(df['close']).rsi()
df['ema20'] = ta.trend.ema_indicator(df['close'], window=20)
df['ema50'] = ta.trend.ema_indicator(df['close'], window=50)
df['macd'] = ta.trend.macd(df['close'])

df = df.dropna()

# ------------------------
# 3. CREATE MULTI-HORIZON LABELS
# ------------------------
short_horizon = 10
mid_horizon = 50
long_horizon = 200

df['future_short'] = df['close'].shift(-short_horizon)
df['future_mid'] = df['close'].shift(-mid_horizon)
df['future_long'] = df['close'].shift(-long_horizon)

df['label_short'] = (df['future_short'] > df['close']).astype(int)
df['label_mid']   = (df['future_mid'] > df['close']).astype(int)
df['label_long']  = (df['future_long'] > df['close']).astype(int)

df = df.dropna()

# ------------------------
# 4. CREATE SEQUENCES
# ------------------------
sequence_length = 50

features = ['open','high','low','close','volume','rsi','ema20','ema50','macd']

X = []
y = []

for i in range(len(df) - sequence_length):
    X.append(df[features].iloc[i:i+sequence_length].values)
    
    y.append([
        df['label_short'].iloc[i+sequence_length],
        df['label_mid'].iloc[i+sequence_length],
        df['label_long'].iloc[i+sequence_length]
    ])

X = np.array(X)
y = np.array(y)

# ------------------------
# 5. TRAIN TEST SPLIT
# ------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# ------------------------
# 6. BUILD MODEL
# ------------------------
model = Sequential()
model.add(LSTM(64, input_shape=(sequence_length, len(features))))
model.add(Dense(32, activation='relu'))
model.add(Dense(3, activation='sigmoid'))  # 3 outputs

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# ------------------------
# 7. TRAIN MODEL
# ------------------------
model.fit(X_train, y_train, epochs=10, batch_size=32)

# ------------------------
# 8. SAVE MODEL
# ------------------------
model.save("multi_trend_model.h5")

print("✅ Model trained and saved as multi_trend_model.h5")