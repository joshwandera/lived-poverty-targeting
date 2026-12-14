"""Scoring logic for the CASE model (Context-Aware Stacked Ensemble).

Rebuilds, for one locality and respondent profile, exactly the feature
matrices used in training (see the article notebook, Section 10) and returns
the probability of severe lived poverty plus its percentile within the
respondent's country.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

EA_BINARY = ['EA_SVC_A', 'EA_SVC_B', 'EA_SVC_C', 'EA_SVC_D', 'EA_SVC_E',
             'EA_FAC_A', 'EA_FAC_B', 'EA_FAC_C', 'EA_FAC_D', 'EA_FAC_E',
             'EA_FAC_F', 'EA_FAC_F2', 'EA_FAC_G']


def load_bundle(path=Path(__file__).with_name('case_model.joblib')):
    return joblib.load(path)


def build_features(bundle, profile):
    """profile: dict with COUNTRY (int code), URBRUR (1 urban, 2 rural, 3 peri-urban),
    the 13 EA_ binary items (0/1 or None), EA_ROAD_C (1-6 or None), Q1 (age),
    Q94 (education 0-9), female (0/1). None means 'not observed'."""
    row = {f: profile.get(f) for f in bundle['base_features'] if f not in ('urban', 'peri_urban')}
    row['urban'] = int(profile['URBRUR'] == 1)
    row['peri_urban'] = int(profile['URBRUR'] == 3)
    raw = pd.DataFrame([row], dtype=float)[bundle['base_features']]

    # base matrix X: missing indicators then median imputation (training medians)
    X = raw.copy()
    for c in bundle['missing_cols']:
        X[c + '_missing'] = raw[c].isna().astype(int)
    X = X.fillna(pd.Series(bundle['medians']))
    X = X.reindex(columns=bundle['X_columns'])

    # country one-hot
    country = int(profile['COUNTRY'])
    oh_cols = [c for c in bundle['B1_columns'] if c.startswith('c_')]
    OH = pd.DataFrame([[int(c == f'c_{country}') for c in oh_cols]], columns=oh_cols)

    # locality features
    items = [profile.get(f) for f in EA_BINARY]
    observed = [v for v in items if v is not None]
    infra = float(np.mean(observed)) if observed else bundle['infra_median']
    loc = pd.DataFrame([{
        'infra_index': infra,
        'infra_rel': infra - bundle['country_infra_mean'].get(country, infra),
        'bore_x_piped': int((profile.get('EA_SVC_E') or 0) * (profile.get('EA_SVC_B') or 0)),
    }])
    te = bundle['te_map'].get(country, bundle['te_prior'])

    B1 = pd.concat([X, OH], axis=1).reindex(columns=bundle['B1_columns'], fill_value=0)
    C2 = pd.concat([X, OH, loc], axis=1).assign(country_te=te).reindex(columns=bundle['C2_columns'], fill_value=0)
    return B1, C2


def score(bundle, profile):
    B1, C2 = build_features(bundle, profile)
    m = bundle['models']
    z = np.column_stack([m['lr_country'].predict_proba(B1)[:, 1],
                         m['xgb_clf'].predict_proba(C2)[:, 1],
                         m['xgb_reg'].predict(C2)])
    p = float(bundle['meta'].predict_proba(z)[:, 1][0])
    q = np.asarray(bundle['score_percentiles'][int(profile['COUNTRY'])])
    pct = float(np.searchsorted(q, p) / (len(q) - 1) * 100)
    return {'probability': p, 'country_percentile': min(pct, 100.0),
            'expected_lpi': float(z[0, 2]), 'country_prior': bundle['te_map'].get(int(profile['COUNTRY']))}
