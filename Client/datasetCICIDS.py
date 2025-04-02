import numpy as np
import pandas as pd
import warnings
from sklearn.preprocessing import MinMaxScaler

# 설정 직접 포함
INTERNAL_NETWORK_IPs = [
    '192.168.10.50', '192.168.10.51', '192.168.10.19', '192.168.10.17', '192.168.10.16',
    '192.168.10.12', '192.168.10.9', '192.168.10.5', '192.168.10.8', '192.168.10.14',
    '192.168.10.15', '192.168.10.25'
]

PUBLIC_FACING_IPs = ['205.174.165.68', '205.174.165.66']

COL_TO_ONEHOT = ["Protocol"]

COL_TO_NORM = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Mean",
    "Fwd Packet Length Std", "Fwd IAT Mean", "Fwd IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Bwd IAT Mean", "Bwd IAT Std", "Packet Length Mean", "Packet Length Std",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "URG Flag Count", "CWE Flag Count", "ECE Flag Count", "Average Packet Size",
    "Avg Fwd Segment Size", "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Init_Win_bytes_forward", "min_seg_size_forward", "Active Mean", "Active Std",
    "Active Max", "Active Min"
]

COL_FOR_SCORING = ["Label"]

COL_TO_USE = COL_TO_ONEHOT + COL_TO_NORM + COL_FOR_SCORING

LABEL_MAPPING = {
    'BENIGN': False, 'Bot': True, 'DDoS': True, 'DoS GoldenEye': True, 'DoS Hulk': True,
    'DoS Slowhttptest': True, 'DoS slowloris': True, 'FTP-Patator': True, 'Heartbleed': True,
    'Infiltration': True, 'PortScan': True, 'SSH-Patator': True,
    "Web Attack - Brute Force": True, "Web Attack - Sql Injection": True,
    "Web Attack - XSS": True
}

NORM_METHOD = MinMaxScaler()

def gen_train_valid_data(benign_only=False):
    training_df = pd.read_csv("CICIDS_Splitted/client_train.csv", encoding='utf-8', na_values='Infinity')
    testing_df = pd.read_csv("CICIDS_Splitted/client_test.csv", encoding='utf-8', na_values='Infinity')

    training_df.columns = training_df.columns.str.strip()
    testing_df.columns = testing_df.columns.str.strip()

    if "Label" not in training_df.columns or "Label" not in testing_df.columns:
        raise ValueError("Missing 'Label' column in training or testing dataset.")

    use_cols = [col for col in COL_TO_USE if col in training_df.columns]
    ip_cols = [col for col in ["Source IP", "Destination IP"] if col in training_df.columns]
    training_df = training_df[use_cols + ip_cols]
    testing_df = testing_df[use_cols + ip_cols]

    orig_y_train = training_df["Label"].values.copy()
    orig_y_test = testing_df["Label"].values.copy()

    training_df["Label"] = training_df["Label"].map(LABEL_MAPPING)
    testing_df["Label"] = testing_df["Label"].map(LABEL_MAPPING)

    if training_df["Label"].isnull().any() or testing_df["Label"].isnull().any():
        raise ValueError("라벨 매핑 중 누락된 라벨이 있습니다! 매핑을 확인하세요.")

    scaler = NORM_METHOD
    for col in COL_TO_NORM:
        for df in [training_df, testing_df]:
            if col in df.columns:
                df[col] = df[col].replace([np.inf, -np.inf], np.nan)
                df[col].fillna(df[col].mean(), inplace=True)
        training_df[col] = scaler.fit_transform(training_df[col].values.reshape(-1, 1))
        testing_df[col] = scaler.transform(testing_df[col].values.reshape(-1, 1))

    for col in COL_TO_ONEHOT:
        if col in training_df.columns:
            dummies_train = pd.get_dummies(training_df[col], prefix=col)
            dummies_test = pd.get_dummies(testing_df[col], prefix=col)
            training_df = pd.concat([training_df.drop(col, axis=1), dummies_train], axis=1)
            testing_df = pd.concat([testing_df.drop(col, axis=1), dummies_test], axis=1)
            training_df, testing_df = training_df.align(testing_df, join='outer', axis=1, fill_value=0)

    if "Source IP" in training_df.columns and "Destination IP" in training_df.columns:
        for df in [training_df, testing_df]:
            df['Internal Source IP'] = df['Source IP'].isin(INTERNAL_NETWORK_IPs).astype(int)
            df['Internal Dest IP'] = df['Destination IP'].isin(INTERNAL_NETWORK_IPs).astype(int)
            df['Public Facing Source IP'] = df['Source IP'].isin(PUBLIC_FACING_IPs).astype(int)
            df['Public Facing Dest IP'] = df['Destination IP'].isin(PUBLIC_FACING_IPs).astype(int)
            df['External Source IP'] = (~df['Source IP'].isin(INTERNAL_NETWORK_IPs + PUBLIC_FACING_IPs)).astype(int)
            df['External Dest IP'] = (~df['Destination IP'].isin(INTERNAL_NETWORK_IPs + PUBLIC_FACING_IPs)).astype(int)
        training_df.drop(["Source IP", "Destination IP"], axis=1, inplace=True)
        testing_df.drop(["Source IP", "Destination IP"], axis=1, inplace=True)

    # Timestamp 컬럼 제거 (float 변환 방지)
    for df in [training_df, testing_df]:
        if "Timestamp" in df.columns:
            df.drop("Timestamp", axis=1, inplace=True)

    X_train = training_df.drop("Label", axis=1).values
    y_train_raw = training_df["Label"].values
    X_test = testing_df.drop("Label", axis=1).values
    y_test_raw = testing_df["Label"].values

    # NaN 처리 및 타입 강제 변환
    X_train = np.nan_to_num(X_train).astype(np.float32)
    X_test = np.nan_to_num(X_test).astype(np.float32)

    y_train = np.array(y_train_raw != False, dtype=np.int8)
    y_test = np.array(y_test_raw != False, dtype=np.int8)

    if benign_only:
        benign_indices = np.where(y_train == 0)[0]
        return X_train[benign_indices], y_train[benign_indices], X_test, y_test, orig_y_train[benign_indices], orig_y_test
    else:
        return X_train, y_train, X_test, y_test, orig_y_train, orig_y_test