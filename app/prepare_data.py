"""Jalankan SEKALI di komputermu untuk membuat data/fifa23_eropa.csv (kecil, aman untuk GitHub).

    python prepare_data.py "male_players (legacy).csv"
    (atau berkas .zip-nya)
"""
import sys
import pandas as pd
from adm_core import filter_raw, clean, TARGET, FEATURES, HELPERS

path = sys.argv[1] if len(sys.argv) > 1 else 'male_players (legacy).csv'
raw = pd.read_csv(path, low_memory=False, usecols=['fifa_version', TARGET] + FEATURES + HELPERS)
df, steps = filter_raw(raw)
df, _, dropped = clean(df)
print(steps, '| baris dihapus:', dropped, '| data bersih:', len(df))
df[[TARGET] + FEATURES + HELPERS].to_csv('data/fifa23_eropa.csv', index=False)
print('Tersimpan: data/fifa23_eropa.csv')
