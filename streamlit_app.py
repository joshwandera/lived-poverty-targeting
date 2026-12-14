"""Lived-poverty targeting simulator (DSA 8201 article deployment).

Two tools:
1. Targeting simulator: for a chosen budget, how many severely deprived
   households would each targeting method reach? (out-of-fold results)
2. Locality scorer: score one locality and respondent profile with the CASE model.

Run locally:  streamlit run streamlit_app.py
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from case_scoring import EA_BINARY, load_bundle, score

HERE = Path(__file__).parent
st.set_page_config(page_title='Lived poverty targeting simulator', layout='wide')


@st.cache_resource
def get_bundle():
    return load_bundle(HERE / 'case_model.joblib')


@st.cache_data
def get_curves():
    return json.load(open(HERE / 'simulator_curves.json'))


bundle, sim = get_bundle(), get_curves()
NAMES = {'EA_SVC_A': 'Electricity grid', 'EA_SVC_B': 'Piped water system', 'EA_SVC_C': 'Sewage system',
         'EA_SVC_D': 'Mobile phone service', 'EA_SVC_E': 'Borehole or tubewell', 'EA_FAC_A': 'Post office',
         'EA_FAC_B': 'School', 'EA_FAC_C': 'Police station', 'EA_FAC_D': 'Health clinic',
         'EA_FAC_E': 'Market stalls', 'EA_FAC_F': 'Bank or money services', 'EA_FAC_F2': 'Government office',
         'EA_FAC_G': 'Paid transport'}
LABEL = {'Random': 'Random selection', 'Country rule': 'Country rule (national poverty rate)',
         'XGBoost': 'Standard XGBoost (infrastructure + demographics)', 'CASE (proposed)': 'CASE (proposed)'}

st.title('Can observable infrastructure find the poorest?')
st.caption('Afrobarometer Round 9, 53,412 respondents in 39 African countries. Target: severe lived poverty '
           '(Lived Poverty Index of 2.2 or above). Josiah Wandera, Strathmore University.')

tab1, tab2, tab3 = st.tabs(['Targeting simulator', 'Score a locality', 'About'])

with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        scope = st.selectbox('Population', list(sim['scopes']), index=0)
        info = sim['scopes'][scope]
        default = int(round(info['prevalence'] * 100))
        budget = st.slider('Budget: share of households the programme can reach (%)', 1, 100, max(default, 1))
        st.metric('Severe lived poverty in this population', f"{info['prevalence']:.1%}")
        rows = []
        for m, curve in info['curves'].items():
            reached = curve[budget - 1]
            rows.append({'Method': LABEL[m], 'Severe households reached (%)': round(reached * 100, 1),
                         'Missed (exclusion error, %)': round((1 - reached) * 100, 1)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    with c2:
        long = pd.DataFrame([{'Budget (%)': b, 'Reached (%)': v * 100, 'Method': LABEL[m]}
                             for m, curve in info['curves'].items() for b, v in zip(sim['budgets'], curve)])
        chart = (alt.Chart(long).mark_line().encode(
            x='Budget (%):Q', y='Reached (%):Q', color=alt.Color('Method:N', legend=alt.Legend(orient='bottom')))
            + alt.Chart(pd.DataFrame({'b': [budget]})).mark_rule(strokeDash=[4, 4]).encode(x='b:Q'))
        st.altair_chart(chart.properties(height=380), width='stretch')
    st.caption(sim['note'])

with tab2:
    countries = {v: k for k, v in sorted(bundle['countries'].items(), key=lambda kv: kv[1])}
    c1, c2, c3 = st.columns(3)
    with c1:
        cname = st.selectbox('Country', list(countries))
        settle = st.radio('Settlement type', ['Urban', 'Rural', 'Peri-urban'], index=1, horizontal=True)
        road = st.select_slider('Road condition, last 5 km',
                                ['Not observed', 'Impassable', 'Very poor', 'Poor', 'Fair', 'Good', 'Very good'],
                                value='Fair')
    with c2:
        st.markdown('**Observed in the enumeration area**')
        present = {f: st.checkbox(NAMES[f], value=f in ('EA_SVC_D', 'EA_FAC_B', 'EA_FAC_E')) for f in EA_BINARY}
    with c3:
        st.markdown('**Respondent**')
        age = st.number_input('Age', 18, 110, 35)
        edu = st.selectbox('Education', ['No formal schooling', 'Informal only', 'Some primary', 'Primary completed',
                                         'Some secondary', 'Secondary completed', 'Post-secondary (not university)',
                                         'Some university', 'University completed', 'Post-graduate'], index=3)
        female = st.radio('Gender', ['Female', 'Male'], horizontal=True) == 'Female'
    profile = {'COUNTRY': countries[cname], 'URBRUR': {'Urban': 1, 'Rural': 2, 'Peri-urban': 3}[settle],
               **{f: int(v) for f, v in present.items()},
               'EA_ROAD_C': None if road == 'Not observed' else
               ['Impassable', 'Very poor', 'Poor', 'Fair', 'Good', 'Very good'].index(road) + 1,
               'Q1': age, 'Q94': ['No formal schooling', 'Informal only', 'Some primary', 'Primary completed',
                                  'Some secondary', 'Secondary completed', 'Post-secondary (not university)',
                                  'Some university', 'University completed', 'Post-graduate'].index(edu),
               'female': int(female)}
    out = score(bundle, profile)
    m1, m2, m3 = st.columns(3)
    m1.metric('Probability of severe lived poverty', f"{out['probability']:.0%}")
    m2.metric(f'Rank within {cname}', f"higher than {out['country_percentile']:.0f}% of respondents")
    m3.metric(f'Smoothed severe-poverty rate in sample, {cname}', f"{out['country_prior']:.0%}")
    st.info('A score ranks households for targeting; it is not a diagnosis. In cross-validation the model reached '
            'about 41% of severely deprived households when selecting the top quarter, against 38% for '
            'national-rate targeting and 25% for random selection.')

with tab3:
    st.markdown("""
**What the model is.** CASE (Context-Aware Stacked Ensemble) combines (1) country context encoding,
(2) engineered locality features, (3) nested hyperparameter optimisation, (4) a classifier for severe
poverty and a regressor for the continuous Lived Poverty Index, and (5) a logistic-regression stacker.

**How it was validated.** Repeated 5-fold cross-validation grouped by region (3 repeats), so every test
region was unseen in training. Simulator curves use out-of-fold predictions only.

**Limits.** Enumerator observations record whether a facility exists, not whether it works. The model
adds a few percentage points over national-rate targeting; it should complement, not replace, household
surveys.
""")
