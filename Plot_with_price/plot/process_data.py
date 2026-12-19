
import pandas as pd
import numpy as np


def process_data():
    # Load labels
    label_T = pd.read_csv("/Users/sophiazhang/Documents/Research/RESCUES/Eora26_2016_bp/labels_T.txt", delimiter="\t", names=["Country", "ISO", "Items", "Sector", "unnamed"])
    label_FD = pd.read_csv("/Users/sophiazhang/Documents/Research/RESCUES/Eora26_2016_bp/labels_FD.txt", delimiter="\t", names=["Country", "ISO", "Items", "type", "unnamed"])
    label_T['Country_Sector'] = label_T.apply(lambda row: f"{row['Country']}_{row['Sector']}", axis=1)
    label_FD['Country_FD'] = label_FD.apply(lambda row: f"{row['Country']}_{row['type']}", axis=1)
    label_T = label_T.drop(columns=['unnamed'])
    label_FD = label_FD.drop(columns=['unnamed'])

    # Load benchmark data
    Z_old = pd.read_csv("/Users/sophiazhang/Documents/Research/RESCUES/Eora26_2016_bp/Eora26_2016_bp_T.txt", delimiter="\t", names=label_T['Country_Sector'])
    F_old = pd.read_csv("/Users/sophiazhang/Documents/Research/RESCUES/Eora26_2016_bp/Eora26_2016_bp_FD.txt", delimiter="\t", names=label_FD['Country_FD'])
    V_old = pd.read_csv("/Users/sophiazhang/Documents/Research/RESCUES/Eora26_2016_bp/Eora26_2016_bp_VA.txt", delimiter="\t", names=label_T['Country_Sector'])

    Z_old = Z_old.iloc[:4914, :4914]
    F_old = F_old.iloc[:4914, :1134]
    V_old = V_old.iloc[:, :4914]
    Z_old = Z_old.values
    F_old = F_old.values
    V_old = V_old.values
    Z_old[Z_old == 0] = 0.0001

    F_old[F_old < 0] = 0
    F_old[F_old == 0] = 0.0001
    F_T = np.sum(F_old, axis=1)

    Xout = np.sum(Z_old, axis=1) + F_T
    delta = Xout - np.sum(Z_old, axis=0)
    res = np.zeros((Xout.shape))
    res[delta < res] = delta[delta < res]

    F_T = F_T - res
    Xout = np.sum(Z_old, axis=1) + F_T
    V_T = Xout - np.sum(Z_old, axis=0)

    V_T[V_T < 0] = 0
    V_T[V_T == 0] = 0.0001

    IOF = np.zeros(F_old.shape)
    for i in range(F_old.shape[1]):
        IOF[:, i] = F_old[:, i] / np.sum(F_old, axis=1) * F_T
    IOF[np.isnan(IOF)] = 0.0001

    X_new = np.sum(Z_old, axis=1) + F_T

    label_T = label_T.iloc[:4914, :]
    label_FD = label_FD.iloc[:1134, :]

    IOZ_0 = Z_old  # (RRNN, RRNN)
    IOV_0 = V_T.reshape(1, -1)  # (1, RRNN)
    IOX_0 = X_new.reshape(1, -1)  # (1, RRNN)
    IOF_0 = []
    for i in range(0, 189):
        cols = IOF[:, i * 6:(i + 1) * 6]
        col_sum = cols.sum(axis=1)
        IOF_0.append(col_sum[:, np.newaxis])
    IOF_0 = np.concatenate(IOF_0, axis=1)  # (RRNN, RR)

    return IOZ_0, IOV_0, IOX_0, IOF_0


