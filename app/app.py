import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy import stats

import adm_core as core
from adm_core import FEATURES, TARGET

st.set_page_config(page_title='Prediksi Nilai Pasar Pemain FIFA 23', page_icon='⚽', layout='wide')
sns.set_theme(style='whitegrid', font_scale=0.9)
BLUE, RED = '#4A78C2', '#CC4125'

LABEL = {'overall': 'Overall', 'potential': 'Potential', 'age': 'Usia (tahun)', 'height_cm': 'Tinggi (cm)',
         'weight_kg': 'Berat (kg)', 'pace': 'Pace', 'shooting': 'Shooting', 'passing': 'Passing',
         'dribbling': 'Dribbling', 'defending': 'Defending', 'physic': 'Physic',
         'international_reputation': 'International reputation (1-5)', 'weak_foot': 'Weak foot (1-5)',
         'skill_moves': 'Skill moves (1-5)'}


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner='Membaca data...')
def load_prepared(path):
    return pd.read_csv(path)


@st.cache_data(show_spinner='Membaca dan menyaring berkas mentah...')
def load_raw(file):
    raw = pd.read_csv(file, low_memory=False,
                      usecols=['fifa_version', TARGET] + FEATURES + core.HELPERS)
    return core.filter_raw(raw)


@st.cache_data(show_spinner='Melatih OLS, Stepwise, Ridge, validasi silang...')
def run(df):
    return core.run_all(df)


PREPARED = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'fifa23_eropa.csv')
st.title('⚽ Prediksi Nilai Pasar Pemain Liga Eropa (FIFA 23)')
st.caption('Analisis Data Multivariat, Kelompok 11 · S1 Kecerdasan Artifisial UNESA · '
           'Perbandingan OLS, Stepwise AIC, dan Ridge')

steps = None
with st.sidebar:
    st.header('Data')
    up = st.file_uploader('Opsional: unggah CSV mentah FIFA (male_players legacy)', type=['csv', 'zip'])
if up is not None:
    base, steps = load_raw(up)
elif os.path.exists(PREPARED):
    base = load_prepared(PREPARED)
else:
    st.error('Data belum ada. Jalankan `python prepare_data.py` (lihat README) '
             'atau unggah CSV mentah lewat sidebar.')
    st.stop()

df, miss, dropped = core.clean(base)
res = run(df)
models, perf = res['models'], res['perf']

tabs = st.tabs(['Ringkasan', 'Data dan pra-pemrosesan', 'Eksplorasi', 'Model', 'Uji asumsi',
                'Kestabilan dan sensitivitas', 'Demo prediksi'])

# ---------------------------------------------------------------- 0 ringkasan
with tabs[0]:
    c = st.columns(4)
    c[0].metric('Pemain (data bersih)', f'{len(df):,}'.replace(',', '.'))
    c[1].metric('Latih / uji', f"{res['n_tr']:,} / {len(res['y_test']):,}".replace(',', '.'))
    c[2].metric('Adj R² uji (Stepwise)', f"{perf.loc['Stepwise', 'Adj R2 uji']:.4f}")
    c[3].metric('λ Ridge', f"{res['alpha']:.4g}")
    st.subheader('Kinerja pada data uji')
    show = perf[['p dipakai', 'RMSE uji', 'MAE uji', 'Adj R2 uji', 'RMSE uji (Euro)']].copy()
    st.dataframe(show.style.format({'RMSE uji': '{:.4f}', 'MAE uji': '{:.4f}', 'Adj R2 uji': '{:.4f}',
                                    'RMSE uji (Euro)': '{:,.0f}'}), width='stretch')
    st.markdown(
        '- Respons: **ln(value_eur)**; 14 prediktor terstandardisasi (Z-score dari data latih).\n'
        '- Ketiga model memakai **satu** pembagian latih/uji 80:20 (seed 42) dan lipatan 10-fold yang sama.\n'
        '- Asumsi linearitas, normalitas, homoskedastisitas diuji pada **residual setelah pemodelan**; '
        'hanya VIF diuji sebelum pemodelan.')

# ---------------------------------------------------------------- 1 data
with tabs[1]:
    st.subheader('Penyaringan data')
    if steps:
        st.dataframe(pd.DataFrame(steps, columns=['Tahap penyaringan', 'Jumlah pemain']), hide_index=True)
    else:
        st.info('Berkas `data/fifa23_eropa.csv` sudah berisi hasil penyaringan (FIFA 23, liga Eropa, tanpa GK). '
                'Unggah CSV mentah di sidebar untuk melihat tahapnya.')
    st.subheader('Missing value dan nilai tidak valid')
    st.write(f'Baris dihapus (missing atau nilai pasar ≤ 0): **{dropped}**. Data bersih: **{len(df)}** pemain.')
    st.dataframe(miss.rename('jumlah missing').to_frame().T, width='stretch')

    st.subheader('Outlier (aturan 1,5 × IQR)')
    out_tab = core.iqr_table(df, [TARGET] + FEATURES)
    st.dataframe(out_tab.round(2), hide_index=True, width='stretch')
    var = st.selectbox('Boxplot variabel', [TARGET] + FEATURES)
    fig, ax = plt.subplots(figsize=(8, 2.2))
    sns.boxplot(x=df[var], ax=ax, color=BLUE, fliersize=2)
    st.pyplot(fig); plt.close(fig)

    st.subheader('Transformasi logaritma natural')
    sk_raw, sk_ln = stats.skew(df[TARGET]), stats.skew(df['ln_value'])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    sns.histplot(df[TARGET] / 1e6, bins=60, ax=ax[0], color=BLUE)
    ax[0].set(title=f'value_eur (skewness = {sk_raw:.2f})', xlabel='Nilai pasar (juta Euro)')
    sns.histplot(df['ln_value'], bins=60, ax=ax[1], color=BLUE)
    ax[1].set(title=f'ln(value_eur) (skewness = {sk_ln:.2f})', xlabel='ln(Euro)')
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

# ---------------------------------------------------------------- 2 eksplorasi
with tabs[2]:
    st.subheader('Hubungan dengan ln(nilai pasar)')
    v = st.selectbox('Pilih prediktor', FEATURES, index=0)
    r = df[v].corr(df['ln_value'])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.scatter(df[v], df['ln_value'], s=5, alpha=0.3, color=BLUE)
    ax.set(xlabel=v, ylabel='ln(value_eur)', title=f'r = {r:.3f}')
    st.pyplot(fig); plt.close(fig)

    st.subheader('Korelasi Pearson')
    corr = df[FEATURES + ['ln_value']].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, mask=mask, cmap='coolwarm', center=0, annot=True, fmt='.2f', annot_kws={'size': 7}, ax=ax)
    st.pyplot(fig); plt.close(fig)

    st.subheader('Multikolinearitas: VIF (data latih, ambang 10)')
    vif = core.vif_table(res['X_train'])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(vif['variabel'][::-1], vif['VIF'][::-1],
            color=[RED if x > 10 else BLUE for x in vif['VIF'][::-1]])
    ax.axvline(10, color='black', ls='--', lw=1); ax.set_xlabel('VIF')
    st.pyplot(fig); plt.close(fig)
    st.dataframe(vif.round(2), hide_index=True)

# ---------------------------------------------------------------- 3 model
with tabs[3]:
    st.subheader('Stepwise bidirectional (AIC)')
    st.write(f"AIC model penuh: **{res['aic_start']:.2f}**")
    if res['step_path']:
        st.dataframe(pd.DataFrame(res['step_path'], columns=['Langkah', 'AIC setelah langkah']), hide_index=True)
    kept = [FEATURES[i] for i in res['sel_idx']]
    st.write(f'Variabel dipertahankan ({len(kept)}): ' + ', '.join(kept))

    st.subheader('Ridge')
    st.write(f"λ optimal = **{res['alpha']:.4g}** (grid {core.ALPHAS[0]:g} sampai {core.ALPHAS[-1]:g}, "
             'dipilih lewat 10-fold)')
    if res['alpha'] <= core.ALPHAS[0] * 1.0001:
        st.warning('λ berada di batas bawah grid: data hampir tidak membutuhkan penyusutan, Ridge ≈ OLS.')

    st.subheader('Koefisien (prediktor terstandardisasi)')
    ct = res['coef_tab']
    st.dataframe(ct.round(4), width='stretch')
    order = ct.drop(index='(intersep)').abs().sort_values('Ridge', ascending=True).index
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ct.drop(index='(intersep)').loc[order].plot.barh(ax=ax, width=0.8)
    ax.axvline(0, color='black', lw=0.8); ax.set_xlabel('Koefisien')
    st.pyplot(fig); plt.close(fig)

    st.subheader('Aktual vs prediksi (data uji)')
    nm = st.radio('Model', list(models), horizontal=True)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(res['yte'], res['pred_te'][nm], s=6, alpha=0.4, color=BLUE)
    lim = [res['yte'].min(), res['yte'].max()]
    ax.plot(lim, lim, color=RED, lw=1); ax.set(xlabel='ln(aktual)', ylabel='ln(prediksi)')
    st.pyplot(fig); plt.close(fig)
    st.dataframe(perf.round(4), width='stretch')

# ---------------------------------------------------------------- 4 asumsi
with tabs[4]:
    st.subheader('Uji asumsi pada residual data latih')
    st.caption('Keputusan pada α = 0,05. Dengan n besar, uji formal sangat sensitif; baca bersama plot.')
    st.dataframe(res['assump'].round(4), width='stretch')
    nm = st.radio('Model untuk plot residual', list(models), horizontal=True, key='rs')
    resid, fitted = res['resid'][nm], res['fitted'][nm]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].scatter(fitted, resid, s=4, alpha=0.3, color=BLUE); ax[0].axhline(0, color=RED, lw=1)
    ax[0].set(title='Residual vs fitted', xlabel='fitted', ylabel='residual')
    stats.probplot(resid, dist='norm', plot=ax[1]); ax[1].set_title('Q-Q plot')
    ax[2].scatter(fitted, np.sqrt(np.abs(resid / resid.std())), s=4, alpha=0.3, color=BLUE)
    ax[2].set(title='Scale-location', xlabel='fitted', ylabel='√|residual baku|')
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.info('Independensi galat tidak dapat diuji secara murni karena pemain tersarang dalam klub dan liga.')

# ---------------------------------------------------------------- 5 kestabilan
with tabs[5]:
    st.subheader('Kestabilan antar-fold (10-fold)')
    st.dataframe(res['stab'].round(4), width='stretch')
    st.write('**Uji berpasangan RMSE antar-fold** (indikatif, fold tidak saling bebas)')
    st.dataframe(res['paired'].round(5), hide_index=True)
    st.write('**Frekuensi variabel dipilih Stepwise**')
    st.dataframe(res['sel_freq'].to_frame(), width='stretch')
    st.subheader('Pengaruh pengamatan: jarak Cook dan winsorizing')
    cook, n_tr = res['cook'], res['n_tr']
    st.write(f'Jarak Cook maksimum = **{cook.max():.4f}**; D > 4/n: **{(cook > 4 / n_tr).sum()}** '
             f'({100 * (cook > 4 / n_tr).mean():.2f}%); D > 1: **{(cook > 1).sum()}**')
    st.dataframe(res['sens'].round(4), width='stretch')

# ---------------------------------------------------------------- 6 demo
with tabs[6]:
    st.subheader('Demo: prediksi nilai pasar pemain')
    st.caption('Masukkan atribut pemain. Nilai dibakukan memakai rata-rata dan simpangan baku data latih, '
               'lalu dipakai oleh ketiga model.')
    med = df[FEATURES].median()
    lo, hi = df[FEATURES].min(), df[FEATURES].max()
    cols = st.columns(4)
    vals = {}
    for i, f in enumerate(FEATURES):
        with cols[i % 4]:
            vals[f] = st.slider(LABEL[f], int(lo[f]), int(hi[f]), int(med[f]), key=f'sl_{f}')
    pr = core.predict_player(res, vals)
    c = st.columns(3)
    for col, (nm, (ln, eur)) in zip(c, pr.items()):
        col.metric(nm, f'€ {eur:,.0f}'.replace(',', '.'), help=f'ln(nilai) = {ln:.3f}')
    st.caption('Prediksi adalah exp(ln prediksi), sehingga cenderung mendekati median nilai pasar pemain '
               'dengan atribut tersebut, bukan rata-rata. Rating FIFA adalah estimasi permainan, bukan data resmi klub.')
