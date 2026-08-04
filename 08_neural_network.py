import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras

tf.random.set_seed(42)
np.random.seed(42)

os.makedirs("submissions", exist_ok=True)
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')
target_col, id_col = 'rainfall', 'id'

def add_weather_features(df):
    df = df.copy()
    df['temp_range'] = df['maxtemp'] - df['mintemp']
    df['dew_spread'] = df['temparature'] - df['dewpoint']
    df['cloud_humidity_idx'] = (df['cloud'] / 100.0) * (df['humidity'] / 100.0)
    df['sunshine_cloud_ratio'] = df['sunshine'] / (df['cloud'] + 1.0)
    df['day_sin'] = np.sin(2 * np.pi * df['day'] / 365.0)
    df['day_cos'] = np.cos(2 * np.pi * df['day'] / 365.0)
    return df

train_fe = add_weather_features(train_df)
test_fe = add_weather_features(test_df)
features = [c for c in train_fe.columns if c not in [id_col, target_col]]
X, y, X_test = train_fe[features], train_fe[target_col], test_fe[features]

# Neural net can't handle NaN (test set has 1 missing 'winddirection') -> median-impute from TRAIN
X_test = X_test.fillna(X.median())

def build_mlp(input_dim):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                  loss='binary_crossentropy', metrics=['AUC'])
    return model

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_nn = np.zeros(len(X))
test_nn = np.zeros(len(X_test))

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
    X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]

    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_va_s = scaler.transform(X_tr), scaler.transform(X_va)
    X_test_s = scaler.transform(X_test)

    model = build_mlp(X_tr_s.shape[1])
    early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    model.fit(X_tr_s, y_tr, validation_data=(X_va_s, y_va), epochs=150,
              batch_size=32, callbacks=[early_stop], verbose=0)

    oof_nn[va_idx] = model.predict(X_va_s, verbose=0).flatten()
    test_nn += model.predict(X_test_s, verbose=0).flatten() / 5

auc = roc_auc_score(y, oof_nn)
print(f"Neural Network (MLP) CV ROC-AUC: {auc:.4f}")
print(f"Neural Network (MLP) Log Loss:   {log_loss(y, oof_nn):.4f}")

submission = pd.DataFrame({id_col: test_df[id_col], target_col: test_nn})
submission.to_csv('submissions/submission_neural_network.csv', index=False)
print("Saved submissions/submission_neural_network.csv")