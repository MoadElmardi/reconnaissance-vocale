# requirements: librosa, numpy, pandas, soundfile
import os, json, glob, math
import numpy as np
import pandas as pd
import librosa

SR = 16_000
FRAME_LEN = int(0.025 * SR)  # 25 ms
HOP_LEN = int(0.010 * SR)    # 10 ms
N_MELS = 40
N_MFCC = 13
ACTIVE_RMS_THRESH = 0.02      # ajuster si besoin

def load_and_prepare(path, target_len=SR):
    y, sr = librosa.load(path, sr=SR, mono=True)
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    # pré-accentuation
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])
    # trim léger des silences
    yt, _ = librosa.effects.trim(y, top_db=40)
    # recadrage 1.00 s
    if len(yt) < target_len:
        yt = np.pad(yt, (0, target_len - len(yt)))
    else:
        yt = yt[:target_len]
    return yt

def extract_features(y):
    N_FFT = 512
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LEN,
                            win_length=FRAME_LEN, window="hamming")) + 1e-9

    # mel + log-mel / MFCC
    mel = librosa.feature.melspectrogram(S=S**2, sr=SR, n_mels=N_MELS)
    logmel = np.log(mel + 1e-6)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel, ref=np.max), n_mfcc=N_MFCC)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_dd = librosa.feature.delta(mfcc, order=2)

    # FIX: RMS sur le signal, pas sur S (sinon préciser frame_length=N_FFT)
    rms = librosa.feature.rms(y=y, frame_length=FRAME_LEN, hop_length=HOP_LEN, center=True)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=FRAME_LEN, hop_length=HOP_LEN)
    centroid = librosa.feature.spectral_centroid(S=S, sr=SR)
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=SR, roll_percent=0.85)

    # agrégations
    agg = []
    def stats(X):
        return [np.mean(X), np.std(X), np.max(X), np.percentile(X, 90)]

    for k in range(N_MFCC):
        agg += [np.mean(mfcc[k]), np.std(mfcc[k])]
    for k in range(min(5, N_MFCC)):
        agg += [np.mean(mfcc_delta[k]), np.std(mfcc_delta[k])]

    agg += stats(rms[0])
    agg += stats(zcr[0])
    agg += stats(centroid[0])
    agg += stats(rolloff[0])

    ACTIVE_RMS_THRESH = 0.02
    active = (rms[0] > ACTIVE_RMS_THRESH).mean()
    agg.append(float(active))

    mel_mean = mel.mean(axis=1)
    peak_band = int(np.argmax(mel_mean))
    agg.append(float(peak_band))

    return np.array(agg, dtype=np.float32)


def one_hot(index, n_bins):
    v = np.zeros(n_bins, dtype=np.float32)
    v[min(index, n_bins-1)] = 1.0
    return v

def to_binary_vector(feat_vec, thresholds, peak_band, peak_bins=6, n_mels=N_MELS):
    # 1) bits par comparaison à la médiane
    real_feats = feat_vec[:-1]  # tout sauf peak_band (qu’on a mis en fin)
    bits = (real_feats > thresholds).astype(np.uint8)

    # 2) one-hot grossier pour le pic fréquentiel
    # regrouper N_MELS bandes en 'peak_bins' intervalles
    bin_size = math.ceil(n_mels / peak_bins)
    coarse_idx = min(peak_band // bin_size, peak_bins - 1)
    bits = np.concatenate([bits, one_hot(coarse_idx, peak_bins).astype(np.uint8)])
    return bits

def compute_thresholds(X):
    # médiane par dimension (sauf la dernière valeur, peak_band)
    return np.median(X[:, :-1], axis=0)

def build_dataset(wav_paths, labels):
    feats = []
    for p in wav_paths:
        y = load_and_prepare(p)
        f = extract_features(y)
        feats.append(f)
    X = np.vstack(feats)
    peak_bands = X[:, -1].astype(int)
    return X, peak_bands, np.array(labels)

# Exemple d’utilisation
root = "./data"  # dossier racine
classes = ["yes", "no", "stop", "bed", "happy", "cat", "dog", "two", "four", "marvin"]    # classes ciblées
train_files, train_labels, test_files, test_labels = [], [], [], []

# Remplir train/test (ici split simple 80/20 par classe)
for cls in classes:
    files = sorted(glob.glob(os.path.join(root, cls, "*.wav")))
    print(f"{cls}: {len(files)} fichiers trouvés")
    n = len(files); n_train = int(0.8 * n)
    train_files += files[:n_train]; train_labels += [cls]*n_train
    test_files  += files[n_train:]; test_labels  += [cls]*(n - n_train)

X_train, peak_train, y_train = build_dataset(train_files, train_labels)
X_test, peak_test, y_test = build_dataset(test_files, test_labels)

T = compute_thresholds(X_train)                    # seuils de médiane
bits_train = [to_binary_vector(x, T, pb) for x, pb in zip(X_train, peak_train)]
bits_test  = [to_binary_vector(x, T, pb) for x, pb in zip(X_test,  peak_test)]

# Sauvegarde
os.makedirs("out", exist_ok=True)
with open("out/thresholds.json", "w") as f:
    json.dump({"median_thresholds": T.tolist(), "peak_bins": 6, "n_mels": N_MELS}, f)

pd.DataFrame({"label": y_train, **{f"b{i}": [int(b[i]) for b in bits_train] for i in range(len(bits_train[0]))}})\
  .to_csv("out/train_bits.csv", index=False)

pd.DataFrame({"label": y_test, **{f"b{i}": [int(b[i]) for b in bits_test] for i in range(len(bits_test[0]))}})\
  .to_csv("out/test_bits.csv", index=False)
