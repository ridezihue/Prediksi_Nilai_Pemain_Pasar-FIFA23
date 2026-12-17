"""Logika analisis Kelompok 11 (disalin dari Code_Project_ADM_Kelompok11.ipynb)."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import f as f_dist, chi2
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, RidgeCV

SEED = 42
TARGET = 'value_eur'
FEATURES = ['overall', 'potential', 'age', 'height_cm', 'weight_kg',
            'pace', 'shooting', 'passing', 'dribbling', 'defending', 'physic',
            'international_reputation', 'weak_foot', 'skill_moves']
HELPERS = ['league_id', 'league_name', 'player_positions']
EUROPE_LEAGUE_IDS = [1, 4, 10, 13, 14, 16, 17, 19, 20, 31, 32, 41, 50, 53, 54, 56, 60, 61, 62,
                     63, 64, 65, 66, 68, 80, 189, 308, 317, 318, 319, 322, 330, 332, 2076]
K = 10
ALPHAS = np.logspace(-2, 4, 61)


# ---------- pra-pemrosesan ----------
def filter_raw(raw):
    """Dari berkas mentah: FIFA 23 -> liga Eropa -> bukan GK. Mengembalikan (df, langkah)."""
    df = raw[raw['fifa_version'] == 23].drop(columns='fifa_version').copy() if 'fifa_version' in raw else raw.copy()
    steps = [('FIFA 23, semua liga', len(df))]
    df = df[df['league_id'].isin(EUROPE_LEAGUE_IDS)]
    steps.append(('Liga Eropa', len(df)))
    df = df[~df['player_positions'].str.contains('GK', na=False)]
    steps.append(('Tanpa penjaga gawang (GK)', len(df)))
    return df, steps


def clean(df):
    cols = [TARGET] + FEATURES
    n0 = len(df)
    miss = df[cols].isna().sum()
    df = df.dropna(subset=cols)
    df = df[df[TARGET] > 0].reset_index(drop=True)
    df['ln_value'] = np.log(df[TARGET])
    return df, miss, n0 - len(df)


def iqr_table(data, columns):
    rows = []
    for c in columns:
        q1, q3 = data[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((data[c] < lo) | (data[c] > hi)).sum())
        rows.append([c, q1, q3, lo, hi, n_out, round(100 * n_out / len(data), 2)])
    return pd.DataFrame(rows, columns=['variabel', 'Q1', 'Q3', 'batas_bawah', 'batas_atas', 'n_outlier', 'persen'])


def split_scale(df):
    X, y = df[FEATURES], df['ln_value']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=SEED)
    scaler = StandardScaler().fit(X_train)
    return X_train, X_test, y_train, y_test, scaler


def vif_table(X_train):
    Xc = sm.add_constant(X_train)
    vif = pd.DataFrame({'variabel': FEATURES,
                        'VIF': [variance_inflation_factor(Xc.values, i + 1) for i in range(len(FEATURES))]})
    return vif.sort_values('VIF', ascending=False).reset_index(drop=True)


# ---------- model ----------
def add1(X):
    return np.column_stack([np.ones(len(X)), X])


def ols_fit(X, y):
    beta, *_ = np.linalg.lstsq(add1(X), y, rcond=None)
    return beta


def predict_b(beta, X):
    return beta[0] + X @ beta[1:]


def aic_ols(X, y):
    beta = ols_fit(X, y)
    rss = np.sum((y - predict_b(beta, X)) ** 2)
    return len(y) * np.log(rss / len(y)) + 2 * (X.shape[1] + 1)


def stepwise_aic(X, y):
    p = X.shape[1]
    sel = list(range(p))
    cur = aic_ols(X[:, sel], y)
    start = cur
    path = []
    while True:
        cand = []
        for j in range(p):
            if j in sel:
                new_sel = [s for s in sel if s != j]
                aic = aic_ols(X[:, new_sel], y) if new_sel else aic_ols(np.empty((len(y), 0)), y)
                cand.append((aic, new_sel, f'- {FEATURES[j]}'))
            else:
                new_sel = sorted(sel + [j])
                cand.append((aic_ols(X[:, new_sel], y), new_sel, f'+ {FEATURES[j]}'))
        best = min(cand, key=lambda t: t[0])
        if best[0] < cur - 1e-9:
            cur, sel = best[0], best[1]
            path.append((best[2], round(float(cur), 2)))
        else:
            break
    return sel, path, start


def fit_ols(X, y, **kw):
    b = ols_fit(X, y)
    return b[0], b[1:].copy()


def fit_step(X, y, **kw):
    sel, _, _ = stepwise_aic(X, y)
    b = ols_fit(X[:, sel], y)
    coef = np.zeros(X.shape[1]); coef[sel] = b[1:]
    return b[0], coef


def fit_ridge(X, y, alpha=None, **kw):
    m = Ridge(alpha=alpha).fit(X, y)
    return m.intercept_, m.coef_.copy()


def metrics(y, yhat, p):
    n = len(y); sse = np.sum((y - yhat) ** 2); sst = np.sum((y - y.mean()) ** 2)
    r2 = 1 - sse / sst
    return dict(RMSE=np.sqrt(sse / n), MAE=np.mean(np.abs(y - yhat)), R2=r2,
                Adj_R2=1 - (1 - r2) * (n - 1) / (n - p - 1),
                RMSE_Euro=np.sqrt(np.mean((np.exp(y) - np.exp(yhat)) ** 2)))


def residual_tests(X, resid, fitted):
    n = len(resid); A = add1(X); k = A.shape[1]
    fc = (fitted - fitted.mean()) / fitted.std()
    B = np.column_stack([A, fc ** 2, fc ** 3])

    def rss(M, v):
        b, *_ = np.linalg.lstsq(M, v, rcond=None); return np.sum((v - M @ b) ** 2)
    rss_r, rss_u = rss(A, resid), rss(B, resid)
    F = ((rss_r - rss_u) / 2) / (rss_u / (n - k - 2))
    p_reset = f_dist.sf(F, 2, n - k - 2)
    jb, p_jb = stats.jarque_bera(resid)
    skew, kurt = stats.skew(resid), stats.kurtosis(resid, fisher=False)
    e2 = resid ** 2
    rss_bp = rss(A, e2); tss_bp = np.sum((e2 - e2.mean()) ** 2)
    lm = n * (1 - rss_bp / tss_bp)
    p_bp = chi2.sf(lm, k - 1)
    return dict(F_RESET=F, p_RESET=p_reset, JB=jb, p_JB=p_jb, skewness=skew, kurtosis=kurt, LM_BP=lm, p_BP=p_bp)


def run_all(df):
    """Seluruh pipeline model. Mengembalikan dict hasil."""
    X_train, X_test, y_train, y_test, scaler = split_scale(df)
    Xtr = scaler.transform(X_train); Xte = scaler.transform(X_test)
    ytr, yte = y_train.values, y_test.values
    folds = list(KFold(n_splits=K, shuffle=True, random_state=SEED).split(Xtr))

    ridge_cv = RidgeCV(alphas=ALPHAS, cv=folds, scoring='neg_mean_squared_error').fit(Xtr, ytr)
    alpha = float(ridge_cv.alpha_)
    models = {'OLS': fit_ols(Xtr, ytr), 'Stepwise': fit_step(Xtr, ytr), 'Ridge': fit_ridge(Xtr, ytr, alpha=alpha)}
    sel_idx, step_path, aic_start = stepwise_aic(Xtr, ytr)

    coef_tab = pd.DataFrame({nm: m[1] for nm, m in models.items()}, index=FEATURES)
    coef_tab.loc['(intersep)'] = [models[nm][0] for nm in models]

    # kinerja
    rows, pred_te = {}, {}
    for nm, (b0, cf) in models.items():
        p_used = int(np.sum(cf != 0))
        pred_te[nm] = b0 + Xte @ cf
        te = metrics(yte, pred_te[nm], p_used)
        tr = metrics(ytr, b0 + Xtr @ cf, p_used)
        rows[nm] = {'p dipakai': p_used, 'RMSE uji': te['RMSE'], 'MAE uji': te['MAE'],
                    'Adj R2 uji': te['Adj_R2'], 'RMSE uji (Euro)': te['RMSE_Euro'],
                    'RMSE latih': tr['RMSE'], 'Adj R2 latih': tr['Adj_R2']}
    perf = pd.DataFrame(rows).T

    # asumsi residual
    X_used = {'OLS': Xtr, 'Stepwise': Xtr[:, sel_idx], 'Ridge': Xtr}
    fitted, resid = {}, {}
    for nm, (b0, cf) in models.items():
        fitted[nm] = b0 + Xtr @ cf
        resid[nm] = ytr - fitted[nm]
    assump = pd.DataFrame({nm: residual_tests(X_used[nm], resid[nm], fitted[nm]) for nm in models}).T
    assump['Linearitas (RESET)'] = np.where(assump['p_RESET'] > 0.05, 'terpenuhi', 'dilanggar')
    assump['Normalitas (JB)'] = np.where(assump['p_JB'] > 0.05, 'terpenuhi', 'dilanggar')
    assump['Homoskedastisitas (BP)'] = np.where(assump['p_BP'] > 0.05, 'terpenuhi', 'dilanggar')

    # validasi silang
    fitters = {'OLS': fit_ols, 'Stepwise': fit_step, 'Ridge': lambda X, y: fit_ridge(X, y, alpha=alpha)}
    fold_coef = {nm: [] for nm in fitters}; fold_rmse = {nm: [] for nm in fitters}
    for tr_i, va_i in folds:
        for nm, fn in fitters.items():
            b0, cf = fn(Xtr[tr_i], ytr[tr_i])
            fold_coef[nm].append(cf)
            fold_rmse[nm].append(np.sqrt(np.mean((ytr[va_i] - (b0 + Xtr[va_i] @ cf)) ** 2)))
    coef_sd = pd.DataFrame({nm: np.std(np.array(v), axis=0, ddof=1) for nm, v in fold_coef.items()}, index=FEATURES)
    stab = pd.DataFrame({'rata-rata SD koefisien': coef_sd.mean(), 'SD maks.': coef_sd.max(),
                         'RMSE rata-rata antar-fold': pd.Series({nm: np.mean(v) for nm, v in fold_rmse.items()}),
                         'SD RMSE antar-fold': pd.Series({nm: np.std(v, ddof=1) for nm, v in fold_rmse.items()})})
    rows = []
    for a, b in [('OLS', 'Stepwise'), ('OLS', 'Ridge'), ('Stepwise', 'Ridge')]:
        da, db = np.array(fold_rmse[a]), np.array(fold_rmse[b])
        t, pt = stats.ttest_rel(da, db)
        try:
            w, pw = stats.wilcoxon(da, db)
        except ValueError:
            pw = np.nan
        rows.append([f'{a} vs {b}', np.mean(da - db), t, pt, pw])
    paired = pd.DataFrame(rows, columns=['pasangan', 'selisih rata-rata RMSE', 't', 'p (t berpasangan)', 'p (Wilcoxon)'])
    sel_freq = pd.Series((np.array(fold_coef['Stepwise']) != 0).sum(axis=0), index=FEATURES,
                         name=f'dipilih Stepwise (dari {K} fold)')

    # Cook + winsorizing
    A = add1(Xtr); Q, _ = np.linalg.qr(A); h = (Q ** 2).sum(axis=1)
    e = resid['OLS']; k_ = A.shape[1]; n_tr = len(ytr); s2_ = np.sum(e ** 2) / (n_tr - k_)
    cook = (e ** 2 / (k_ * s2_)) * h / (1 - h) ** 2
    lo_, hi_ = np.percentile(Xtr, 1, axis=0), np.percentile(Xtr, 99, axis=0)
    ylo, yhi = np.percentile(ytr, [1, 99])
    Xw, yw = np.clip(Xtr, lo_, hi_), np.clip(ytr, ylo, yhi)
    cv_w = RidgeCV(alphas=ALPHAS, cv=folds, scoring='neg_mean_squared_error').fit(Xw, yw)
    fits_w = {'OLS': fit_ols(Xw, yw), 'Stepwise': fit_step(Xw, yw), 'Ridge': fit_ridge(Xw, yw, alpha=float(cv_w.alpha_))}
    sens = pd.DataFrame({
        'RMSE uji (data asli)': {nm: metrics(yte, models[nm][0] + Xte @ models[nm][1], 1)['RMSE'] for nm in models},
        'RMSE uji (winsorize)': {nm: metrics(yte, b0 + Xte @ cf, 1)['RMSE'] for nm, (b0, cf) in fits_w.items()}})
    sens['selisih'] = sens['RMSE uji (winsorize)'] - sens['RMSE uji (data asli)']

    return dict(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, scaler=scaler,
                alpha=alpha, models=models, sel_idx=sel_idx, step_path=step_path, aic_start=aic_start,
                coef_tab=coef_tab, perf=perf, assump=assump, fitted=fitted, resid=resid,
                pred_te=pred_te, yte=yte, coef_sd=coef_sd, stab=stab, paired=paired, sel_freq=sel_freq,
                cook=cook, n_tr=n_tr, sens=sens, fold_rmse=fold_rmse)


def predict_player(res, values: dict):
    """Prediksi nilai pasar (Euro) dari nilai prediktor mentah."""
    x = pd.DataFrame([values], columns=FEATURES)
    xs = res['scaler'].transform(x)
    out = {}
    for nm, (b0, cf) in res['models'].items():
        ln = float((b0 + xs @ cf)[0])
        out[nm] = (ln, float(np.exp(ln)))
    return out
