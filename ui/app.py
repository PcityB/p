
import streamlit as st
import requests
import os

API = os.getenv('API_BASE_URL', 'http://localhost:8000')

st.set_page_config(page_title='Intraday Pattern Miner', layout='wide')

st.title('Intraday Pattern Miner')

pages = ['Dashboard', 'Datasets', 'Configure Run', 'Runs', 'Run Detail']
choice = st.sidebar.radio('Navigate', pages)

if choice=='Dashboard':
    st.write('System health:')
    try:
        health = requests.get(f'{API}/health', timeout=5).json()
        st.success(health)
    except Exception as e:
        st.error(f'API not reachable: {e}')

elif choice=='Datasets':
    st.subheader('Register Dataset')
    kaggle_ref = st.text_input('Kaggle Reference (owner/dataset)')
    title = st.text_input('Title')
    version = st.text_input('Version', '')
    content_hash = st.text_input('Content Hash (leave blank to compute client-side)', '')
    if st.button('Register'):
        if not content_hash:
            content_hash = 'manual-' + kaggle_ref.replace('/', '_')
        payload = {'kaggle_ref': kaggle_ref, 'title': title, 'version': version, 'content_hash': content_hash, 'metadata_json': {}}
        r = requests.post(f'{API}/datasets', json=payload)
        st.write(r.json())
    st.subheader('Datasets')
    r = requests.get(f'{API}/datasets').json()
    st.dataframe(r)

elif choice=='Configure Run':
    st.subheader('Create Run')
    datasets = requests.get(f'{API}/datasets').json()
    ds_map = {f"{d['id']} - {d['kaggle_ref']}": d['id'] for d in datasets}
    ds_sel = st.selectbox('Dataset', list(ds_map.keys())) if ds_map else None
    instrument = st.text_input('Instrument (e.g., EUR/USD)', 'EUR/USD')
    timeframe = st.selectbox('Timeframe', ['1min','20min','60min'])
    similarity = st.slider('Similarity Threshold', 50, 100, 60)
    grids = st.multiselect('Grid Dimensions', ['10x10','15x10','20x15','25x15'], default=['10x10','15x10','20x15','25x15'])
    if st.button('Launch Run') and ds_sel:
        gd = [tuple(map(int,g.split('x'))) for g in grids]
        payload = {
            'dataset_id': ds_map[ds_sel],
            'instrument_symbol': instrument,
            'timeframe': timeframe,
            'params_json': {'similarity_threshold': similarity, 'grid_dimensions': gd}
        }
        r = requests.post(f'{API}/runs', json=payload)
        st.write(r.json())

elif choice=='Runs':
    st.subheader('Runs')
    runs = requests.get(f'{API}/runs').json()
    st.dataframe(runs)

elif choice=='Run Detail':
    rid = st.number_input('Run ID', min_value=1, step=1)
    if st.button('Load Run'):
        data = requests.get(f'{API}/runs/{rid}').json()
        st.json(data)
        logs = requests.get(f'{API}/logs/{rid}').json()
        st.subheader('Logs')
        st.json(logs)
