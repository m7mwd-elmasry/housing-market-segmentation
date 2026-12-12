import ctypes
import hashlib
import json
import tkinter as tk
from itertools import combinations
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import joblib
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
CLEANED_FILE = ROOT / 'data' / 'clean' / 'cleaned_data.csv'
FEATURES_FILE = ROOT / 'data' / 'clean' / 'prepared_features.csv'
PIPELINE_FILE = ROOT / 'data' / 'clean' / 'preprocessing_pipeline.joblib'
RAW_FILE = ROOT / 'data' / 'realestate dataset.csv'
RESULTS_DIR = ROOT / 'results'

MODELS = {'K-Means': 'kmeans', 'Agglomerative': 'agglomerative', 'DBSCAN': 'dbscan', 'GMM': 'gmm',
          'Bayesian GMM': 'bayesian_gmm', 'HDBSCAN': 'hdbscan'}
NEWER_MODELS = ['Bayesian GMM', 'HDBSCAN']
NEWER_SCORES = 'newer_models_results.csv'
MIN_STABILITY = 0.8
NOISE = 'Noise'
MAX_ROWS = 500
MAX_MAPS = 15
MAX_PROFILES = 30
MIN_BUA_MATCH = 0.95
BLUE = '#2a78d6'
ORANGE = '#eb6834'
AQUA = '#00b894'
PURPLE = '#8e5bd0'
DARK = '#1f3a5f'
LIGHT = '#f4f6f9'
GRAY = '#d5d9df'
FONT = 'Segoe UI'
HIGHER_LOWER = LinearSegmentedColormap.from_list('higher_lower', ['#257de0', '#efefef', '#ec4647'])

SCORES_HELP = """Silhouette (-1 to 1): how close each unit is to its own cluster compared with the nearest other cluster. Higher is better.

Davies-Bouldin: how similar each cluster is to its closest cluster. Lower is better.

Calinski-Harabasz: how far apart the clusters are compared with how spread out they are inside. Higher is better.

ARI (around 0 to 1): how similar two sets of clusters are. 1 means they're the same, and around 0 means they match no more than by chance.

Noise (DBSCAN and HDBSCAN only): units that don't belong to any cluster. Their scores leave them out, so check the noise % too.

There are no correct labels in clustering, so there's no accuracy. No single score decides the best model. The groups also need to make sense."""

COLUMNS = {
    'row_id': 'Row ID',
    'cluster': 'Cluster',
    'Project': 'Project',
    'Park_or_Cluster': 'Park / area',
    'Phase_or_Stage': 'Phase',
    'Unit_Type': 'Unit type',
    'Price': 'Price (EGP)',
    'BUA': 'BUA (sqm)',
    'Land_Area': 'Land (sqm)',
    'Garden_Area': 'Garden (sqm)',
    'Roof_Area': 'Roof (sqm)',
    'Garage Area  (Pricing Structure)': 'Garage (sqm)',
    'Pergola Area  (Pricing Structure)': 'Pergola (sqm)',
}
REQUIRED_COLUMNS = ['Project', 'Park_or_Cluster', 'Phase_or_Stage', 'Unit_Type',
                    'Price', 'BUA', 'Garden_Area']
SIZE_COLUMNS = ['BUA', 'Garden_Area']
HIDDEN_DETAILS = SIZE_COLUMNS + ['total_area', 'n_area_types', 'max_area_share']
AMENITIES = {
    'Garden_Area': 'Garden %',
    'Roof_Area': 'Roof %',
    'Garage Area  (Pricing Structure)': 'Garage %',
    'Pergola Area  (Pricing Structure)': 'Pergola %',
}

NEIGHBORS = 5
SIMILAR_UNITS = 3
CHECK_UNITS = 200
FORM_CHOICES = [
    ('Unit_Type', 'Unit type'),
    ('Park_or_Cluster', 'Park / area'),
    ('Phase_or_Stage', 'Phase'),
    ('Finishing_Specs', 'Finishing'),
]
FORM_FIELDS = [
    ('Price', 'Price (M EGP)', True),
    ('BUA', 'BUA (sqm)', True),
    ('Garden_Area', 'Garden (sqm)', False),
    ('Roof_Area', 'Roof (sqm)', False),
    ('Land_Area', 'Land (sqm)', False),
    ('Penthouse_Area', 'Penthouse (sqm)', False),
    ('Finishing_Price', 'Finishing price (M EGP)', False),
    ('Floor_No', 'Floor', False),
    ('Planned_Delivery_Date', 'Delivery year', False),
]
FORM_LIMITS = {
    'Price': (0, 10_000),
    'BUA': (0, 10_000),
    'Garden_Area': (0, 100_000),
    'Roof_Area': (0, 100_000),
    'Land_Area': (0, 100_000),
    'Penthouse_Area': (0, 100_000),
    'Finishing_Price': (0, 10_000),
    'Floor_No': (-2, 100),
    'Planned_Delivery_Date': (1990, 2100),
}
IN_MILLIONS = ['Price', 'Finishing_Price']
EMPTY_MEANS_NONE = ['Garden_Area', 'Roof_Area', 'Land_Area']
WHOLE_NUMBERS = ['Floor_No', 'Planned_Delivery_Date']
NOT_RECORDED = 'Not recorded'
PREDICT_HELP = ('* required. An empty garden, roof or land means none. Other empty numbers get the median, '
                'like missing values in the data. Details not in the form take the most common value in the project. '
                'The unit goes through the same cleaning pipeline as the data, and the model and setting at the top '
                'decide its cluster.')
HOW_PREDICTED = {
    'K-Means': 'K-Means puts a unit in the cluster with the closest center.',
    'Agglomerative': ("Agglomerative can't place new units by itself, so the unit goes to the cluster of most "
                      f'of its {NEIGHBORS} most similar units.'),
    'DBSCAN': 'DBSCAN puts a unit in a cluster if it is within eps of a core unit of that cluster. If not, it is noise.',
    'GMM': 'GMM puts a unit in the cluster where it is most likely, using the mean and spread of each cluster.',
    'Bayesian GMM': ('Bayesian GMM puts a unit in the cluster where it is most likely, using the mean and spread of '
                     'each cluster.'),
    'HDBSCAN': ("HDBSCAN can't place new units by itself here, so the unit goes to the cluster of most of its "
                f'{NEIGHBORS} most similar units. If most of them are noise, it is noise.'),
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def result_files(name):
    scores = NEWER_SCORES if name in [MODELS[model] for model in NEWER_MODELS] else f'{name}_scores.csv'
    return [RESULTS_DIR / f'{name}_labels.csv', RESULTS_DIR / scores, RESULTS_DIR / f'{name}_info.json']


def check_sizes(units):
    raw = pd.read_csv(RAW_FILE, usecols=['Model'], low_memory=False).loc[units.index]
    size = pd.to_numeric(raw['Model'].astype('string').str.extract(r'(\d{2,3}(?:\.\d+)?)\s*$')[0], errors='coerce')
    size = size[size.between(40, 600)]
    if size.empty:
        return 'not checked'

    bua_match = (units.loc[size.index, 'BUA'] - size).abs() <= 2
    garden_match = (units.loc[size.index, 'Garden_Area'] - size).abs() <= 2
    if (garden_match & ~bua_match).any():
        return 'possible swap'
    if bua_match.mean() >= MIN_BUA_MATCH:
        return 'no swap found'
    return 'not clear'


def make_settings(model, scores, info):
    data = scores.copy()
    if model in NEWER_MODELS:
        data = data[data['model'] == model].copy()
        data['column'] = data['label_column']
        numbers = data['params'].str.findall(r'=(\w+)')
        data['order'] = [int(values[0]) for values in numbers]
        data = data.sort_values(['order', 'column'])
        numbers = numbers.loc[data.index]
        if model == 'HDBSCAN':
            data['setting'] = [f"size {size}, min_samples {samples.replace('None', 'auto')}" for size, samples in numbers]
        else:
            data['setting'] = [f'{values[0]} components' for values in numbers]
        chosen = info.get('chosen')
    elif model in ('K-Means', 'Agglomerative'):
        data['column'] = [f'{MODELS[model]}_k{k}' for k in data['k']]
        data['setting'] = [f'k = {k}' for k in data['k']]
        data['n_clusters'] = data['k']
        chosen = None if info.get('chosen_k') is None else f"{MODELS[model]}_k{info['chosen_k']}"
    elif model == 'GMM':
        data['column'] = [f'gmm_components_{k}' for k in data['n_components']]
        data['setting'] = [f'{k} components' for k in data['n_components']]
        if 'n_clusters' not in data:
            data['n_clusters'] = data['n_components']
        chosen = info.get('chosen')
    else:
        data = data.sort_values(['min_samples', 'eps'])
        data['column'] = data['name']
        for digits in (2, 4, 6):
            data['setting'] = [f'eps {eps:.{digits}f}, min_samples {m}'
                               for eps, m in zip(data['eps'], data['min_samples'])]
            if data['setting'].is_unique:
                break
        if not data['setting'].is_unique:
            data['setting'] = data['column']
        chosen = info.get('chosen')
    if 'noise_ratio' not in data:
        data['noise_ratio'] = 0.0
    data['model'] = model
    return data.reset_index(drop=True), chosen


def load_data():
    files = [CLEANED_FILE, FEATURES_FILE, RAW_FILE]
    for name in MODELS.values():
        files += result_files(name)
    missing = [file.name for file in files if not file.exists()]
    if missing:
        raise ValueError('Missing files: ' + ', '.join(missing) +
                         '\n\nPull the latest data and run the model notebooks.')

    features_hash = file_hash(FEATURES_FILE)
    cleaned_hash = file_hash(CLEANED_FILE)
    units = pd.read_csv(CLEANED_FILE, index_col='row_id')
    missing = [col for col in REQUIRED_COLUMNS if col not in units]
    if missing:
        raise ValueError('Missing columns in cleaned_data.csv: ' + ', '.join(missing))

    labels, settings, infos = [], {}, {}
    for model, name in MODELS.items():
        notebook = 'newer_models' if model in NEWER_MODELS else name
        labels_file, scores_file, info_file = result_files(name)
        info = json.loads(info_file.read_text(encoding='utf-8'))
        if info['features_hash'] != features_hash or info['cleaned_hash'] != cleaned_hash:
            raise ValueError(f'The data has changed since the {model} results were saved.'
                             f'\n\nRun {notebook}.ipynb again.')
        model_labels = pd.read_csv(labels_file, index_col='row_id')
        if not units.index.is_unique or not units.index.equals(model_labels.index):
            raise ValueError(f"The {model} labels don't match the units.\n\nRun {notebook}.ipynb again.")
        table, chosen = make_settings(model, pd.read_csv(scores_file), info)
        if not set(table['column']) <= set(model_labels.columns):
            raise ValueError(f"The {model} scores and labels don't match.\n\nRun {notebook}.ipynb again.")
        if chosen is not None and chosen not in set(table['column']):
            raise ValueError(f"The chosen {model} result isn't in its labels.\n\nRun {notebook}.ipynb again.")
        info['chosen_column'] = chosen
        labels.append(model_labels)
        settings[model] = table
        infos[model] = info

    for col in ['Project', 'Park_or_Cluster', 'Phase_or_Stage', 'Unit_Type']:
        units[col] = units[col].fillna('Not recorded').astype(str)
    size_check = check_sizes(units)
    return units, pd.concat(labels, axis=1), settings, infos, size_check


def load_final(infos, labels):
    path = RESULTS_DIR / 'final_model.json'
    if not path.exists():
        return None
    try:
        final = json.loads(path.read_text(encoding='utf-8'))
        model = final['model']
        same_data = all(final[key] == infos[model][key] for key in ('features_hash', 'cleaned_hash'))
    except (ValueError, KeyError, TypeError):
        return None
    return final if same_data and final.get('column') in labels else None


def make_map():
    features = pd.read_csv(FEATURES_FILE, index_col='row_id')
    pca = PCA(n_components=2, random_state=42)
    points = pd.DataFrame(pca.fit_transform(features), index=features.index, columns=['x', 'y'])
    return points, pca.explained_variance_ratio_.sum()


def cluster_name(cluster):
    return NOISE if cluster == -1 else cluster


def filter_units(units, cluster='All', project='All', unit_type='All', low=None, high=None):
    data = units
    if cluster == NOISE:
        data = data[data['cluster'] == -1]
    elif cluster != 'All':
        data = data[data['cluster'] == int(cluster)]
    if project != 'All':
        data = data[data['Project'] == project]
    if unit_type != 'All':
        data = data[data['Unit_Type'] == unit_type]
    if low is not None:
        data = data[data['Price'] >= low * 1_000_000]
    if high is not None:
        data = data[data['Price'] <= high * 1_000_000]
    return data


def summarize(data, show_size):
    rows = []
    groups = sorted(data.groupby('cluster'), key=lambda item: (item[0] == -1, item[0]))
    for cluster, group in groups:
        row = {
            'Cluster': cluster_name(cluster),
            'Units': len(group),
            'Units %': round(len(group) / len(data) * 100, 1),
            'Median price (M)': round(group['Price'].median() / 1_000_000, 2),
        }
        if show_size:
            row['Median BUA'] = group['BUA'].median()
        for col, name in AMENITIES.items():
            if col in group and (show_size or col not in SIZE_COLUMNS):
                known = group[col].dropna()
                row[name] = round((known > 0).mean() * 100, 1) if len(known) else None
        row['Top project'] = group['Project'].mode()[0]
        row['Top unit type'] = group['Unit_Type'].mode()[0]
        rows.append(row)
    return pd.DataFrame(rows)


def profile(data, all_units, show_size):
    features = {'Median price (M)': lambda g: g['Price'].median() / 1_000_000}
    if show_size:
        features['Median BUA'] = lambda g: g['BUA'].median()
        features['Garden %'] = lambda g: share(g['Garden_Area'])
    for col, name in [('Land_Area', 'Land %'), ('Roof_Area', 'Roof %'),
                      ('Garage Area  (Pricing Structure)', 'Garage %'),
                      ('Pergola Area  (Pricing Structure)', 'Pergola %')]:
        if col in data:
            features[name] = lambda g, col=col: share(g[col])
    if 'Floor_No' in data:
        features['Median floor'] = lambda g: g['Floor_No'].median()
    if 'Planned_Delivery_Date_year' in data:
        features['Median delivery year'] = lambda g: g['Planned_Delivery_Date_year'].median()

    groups = sorted(data.groupby('cluster'), key=lambda item: (item[0] == -1, item[0]))
    rows = {cluster_name(cluster): {name: get(group) for name, get in features.items()}
            for cluster, group in groups}
    rows['All units'] = {name: get(all_units) for name, get in features.items()}
    return pd.DataFrame(rows).T


def largest_clusters(clusters, limit):
    sizes = clusters[clusters != -1].value_counts()
    room = limit - int((clusters == -1).any())
    shown = sorted(sizes.index[:room]) + ([-1] if (clusters == -1).any() else [])
    note = ''
    if len(sizes) > room:
        note = (f'Showing the {room} largest of {len(sizes)} clusters. '
                'To see another one, pick it in the Cluster filter.')
    return shown, note


def share(values):
    known = values.dropna()
    return (known > 0).mean() * 100 if len(known) else np.nan


def compare_models(settings, infos):
    rows = []
    for model, table in settings.items():
        chosen = infos[model]['chosen_column']
        if chosen is None:
            rows.append({'Model': model, 'Chosen setting': 'None passed the limits'})
            continue
        best = table[table['column'] == chosen].iloc[0]
        rows.append({
            'Model': model,
            'Chosen setting': best['setting'],
            'Clusters': int(best['n_clusters']),
            'Noise %': round(best['noise_ratio'] * 100, 1),
            'Silhouette': round(best['silhouette'], 3),
            'Davies-Bouldin': round(best['davies_bouldin'], 3),
            'Calinski-Harabasz': round(best['calinski_harabasz'], 1),
            'Smallest cluster': int(best['smallest_cluster']),
        })
    table = pd.DataFrame(rows)
    better = {}
    if 'Noise %' not in table:
        return table, better
    scored = table[table['Noise %'] == 0]
    for score, higher in [('Silhouette', True), ('Davies-Bouldin', False), ('Calinski-Harabasz', True)]:
        values = scored.dropna(subset=[score])
        if len(values) < 2:
            continue
        top = values[score].max() if higher else values[score].min()
        winners = values.loc[values[score] == top, 'Model'].tolist()
        better[score] = winners[0] if len(winners) == 1 else 'tie (' + ', '.join(winners) + ')'
    return table, better


def model_agreement(labels, infos, final=None):
    chosen = {model: info['chosen_column'] for model, info in infos.items() if info['chosen_column']}
    agreement = {}
    for first, second in combinations(chosen, 2):
        if final in chosen and final not in (first, second):
            continue
        a, b = labels[chosen[first]], labels[chosen[second]]
        keep = (a != -1) & (b != -1)
        agreement[(first, second)] = adjusted_rand_score(a[keep], b[keep]) if keep.sum() > 1 else np.nan
    return agreement


def load_predictor(units, features):
    if not PIPELINE_FILE.exists():
        raise ValueError(f'{PIPELINE_FILE.name} is missing. Run data_preprocessing.ipynb again.')
    pipeline = joblib.load(PIPELINE_FILE)
    if list(pipeline.named_steps['preprocess'].get_feature_names_out()) != list(features.columns):
        raise ValueError("The saved pipeline doesn't match prepared_features.csv. Run data_preprocessing.ipynb again.")

    raw = pd.read_csv(RAW_FILE, low_memory=False)
    raw = raw.loc[units.index, [col for col in raw.columns if 'source' not in col.lower()]]
    same = (raw['BUA'] == units['BUA']) & (raw['Garden_Area'].fillna(-1) == units['Garden_Area'].fillna(-1))
    check = raw.index[same][:CHECK_UNITS]
    if len(check) == 0 or not np.allclose(pipeline.transform(raw.loc[check]), features.loc[check]):
        raise ValueError("The saved pipeline doesn't give the same features as prepared_features.csv. "
                         'Run data_preprocessing.ipynb again.')
    return pipeline, raw.assign(Project=units['Project'])


def read_unit(texts):
    values = {}
    for col, name, required in FORM_FIELDS:
        text = texts.get(col, '').strip().replace(',', '')
        if not text:
            if required:
                raise ValueError(f'Enter the {name}.')
            values[col] = 0.0 if col in EMPTY_MEANS_NONE else np.nan
            continue
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f'{name} must be a number.') from None
        low, high = FORM_LIMITS[col]
        if not np.isfinite(value) or not low <= value <= high or (required and value == 0):
            sign = 'more than' if required else 'at least'
            low, high = (low, high) if col in WHOLE_NUMBERS else (f'{low:,}', f'{high:,}')
            raise ValueError(f'{name} must be {sign} {low} and at most {high}.')
        if col in WHOLE_NUMBERS and value != int(value):
            raise ValueError(f'{name} must be a whole number.')
        values[col] = value * 1_000_000 if col in IN_MILLIONS else value
    year = values['Planned_Delivery_Date']
    values['Planned_Delivery_Date'] = np.nan if pd.isna(year) else f'{int(year)}-01-01'
    return values


def project_choices(units, project):
    rows = units[units['Project'] == project]
    choices = {}
    for col, _ in FORM_CHOICES:
        values = rows[col].fillna(NOT_RECORDED).astype(str)
        options = sorted(set(values) - {NOT_RECORDED}) + ([NOT_RECORDED] if (values == NOT_RECORDED).any() else [])
        choices[col] = (options, values.mode()[0])
    return choices


def make_unit(examples, project, choices, values):
    rows = examples[examples['Project'] == project]
    if rows.empty:
        raise ValueError(f'There are no units in {project}.')
    unit = rows.mode().iloc[[0]].reset_index(drop=True)
    unit['Project'] = project
    for col, value in {**choices, **values}.items():
        unit[col] = np.nan if value == NOT_RECORDED else value
    return unit


def cluster_rule(model, setting, X, clusters, reg_covar=1e-6):
    ids = np.unique(clusters[clusters != -1])
    if model == 'K-Means':
        centers = np.array([X[clusters == c].mean(axis=0) for c in ids])
        return lambda point: int(ids[((centers - point) ** 2).sum(axis=1).argmin()])

    if model in ('GMM', 'Bayesian GMM'):
        means = np.array([X[clusters == c].mean(axis=0) for c in ids])
        spread = np.array([X[clusters == c].var(axis=0) for c in ids]) + reg_covar
        weights = np.array([(clusters == c).mean() for c in ids])

        def most_likely(point):
            scores = np.log(weights) - 0.5 * (np.log(2 * np.pi * spread) + (point - means) ** 2 / spread).sum(axis=1)
            return int(ids[scores.argmax()])
        return most_likely

    if model == 'DBSCAN':
        eps, min_samples = float(setting['eps']), int(setting['min_samples'])
        nearby = NearestNeighbors(radius=eps).fit(X).radius_neighbors(X, return_distance=False)
        core = np.array([len(units) for units in nearby]) >= min_samples
        if not core.any():
            return lambda point: -1
        nearest_core = NearestNeighbors(n_neighbors=1).fit(X[core])
        core_clusters = clusters[core]

        def within_eps(point):
            distance, position = nearest_core.kneighbors(point[None])
            return int(core_clusters[position[0, 0]]) if distance[0, 0] <= eps else -1
        return within_eps

    nearest = NearestNeighbors(n_neighbors=min(NEIGHBORS, len(X))).fit(X)

    def most_neighbors(point):
        votes = clusters[nearest.kneighbors(point[None], return_distance=False)[0]]
        values, counts = np.unique(votes, return_counts=True)
        top = set(values[counts == counts.max()])
        return int(next(vote for vote in votes if vote in top))
    return most_neighbors


def describe_unit(unit, members, units, show_size):
    rows = [('Price (M EGP)', 'Price', 1_000_000)]
    if show_size:
        rows += [('BUA (sqm)', 'BUA', 1), ('Garden (sqm)', 'Garden_Area', 1)]
    rows += [('Roof (sqm)', 'Roof_Area', 1), ('Land (sqm)', 'Land_Area', 1), ('Penthouse (sqm)', 'Penthouse_Area', 1),
             ('Finishing price (M EGP)', 'Finishing_Price', 1_000_000), ('Floor', 'Floor_No', 1)]
    year = pd.to_datetime(unit['Planned_Delivery_Date'], errors='coerce').dt.year.iloc[0]
    table = []
    for name, col, scale in rows:
        if col not in units:
            continue
        value = pd.to_numeric(unit[col], errors='coerce').iloc[0]
        table.append([name, value / scale, members[col].median() / scale, units[col].median() / scale])
    if 'Planned_Delivery_Date_year' in units:
        col = 'Planned_Delivery_Date_year'
        table.append(['Delivery year'] + ['-' if pd.isna(value) else f'{value:.0f}'
                                          for value in (year, members[col].median(), units[col].median())])
    return pd.DataFrame(table, columns=['Detail', 'This unit', 'Same cluster (median)', 'All units (median)'])


def read_price(text):
    if not text.strip():
        return None
    price = float(text)
    if not 0 <= price < float('inf'):
        raise ValueError
    return price


def format_value(value):
    if pd.isna(value):
        return '-'
    if isinstance(value, float):
        return f'{value:,.3f}'.rstrip('0').rstrip('.')
    return str(value)


class App(tk.Tk):
    def __init__(self, units, labels, settings, infos, size_check):
        super().__init__()
        self.units = units
        self.labels = labels
        self.settings = settings
        self.infos = infos
        self.final = load_final(infos, labels)
        self.size_check = size_check
        self.show_size = size_check == 'no swap found'
        self.sort_column = None
        self.descending = False
        self.last_prices = ('', '')
        self.points, self.variance = make_map()
        self.zoom = max(1, self.winfo_fpixels('1i') / 96)
        self.features = pd.read_csv(FEATURES_FILE, index_col='row_id')
        self.rules = {}
        self.new_unit = None
        try:
            self.pipeline, self.examples = load_predictor(units, self.features)
            self.predict_error = None
        except Exception as error:
            self.pipeline, self.examples = None, None
            self.predict_error = str(error)

        self.title('Housing Market Segmentation')
        width = min(self.resize(1200), self.winfo_screenwidth() - self.resize(40))
        height = min(self.resize(760), self.winfo_screenheight() - self.resize(100))
        self.geometry(f'{width}x{height}')
        self.minsize(min(width, self.resize(1050)), min(height, self.resize(700)))
        self.configure(bg=LIGHT)

        self.set_style()
        self.create_header()
        self.create_warning()
        self.create_filters()
        self.create_totals()
        self.status = ttk.Label(self, padding=(10, 4))
        self.status.pack(side='bottom', fill='x')
        self.create_tabs()
        self.draw_comparison()
        self.change_model()

    def resize(self, value):
        return int(value * self.zoom)

    def set_style(self):
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('.', font=(FONT, 9), background=LIGHT)
        style.configure('Treeview', rowheight=self.resize(25), background='white', fieldbackground='white')
        style.configure('Treeview.Heading', font=(FONT, 9, 'bold'))
        style.map('Treeview', background=[('selected', BLUE)], foreground=[('selected', 'white')])
        style.map('TCombobox', fieldbackground=[('readonly', 'white')],
                  selectbackground=[('readonly', 'white')], selectforeground=[('readonly', 'black')])
        style.configure('TNotebook.Tab', padding=(14, 6))
        style.map('TNotebook.Tab', background=[('selected', 'white')],
                  padding=[('selected', (14, 6))])

    def create_header(self):
        header = tk.Frame(self, bg=DARK, padx=14, pady=8)
        header.pack(fill='x')
        tk.Label(header, text='Housing Market Segmentation', bg=DARK, fg='white',
                 font=(FONT, 15, 'bold')).pack(side='left')
        tk.Button(header, text='How to read the scores', bg='white', fg=DARK, relief='flat', padx=10,
                  command=lambda: messagebox.showinfo('How to read the scores', SCORES_HELP)).pack(side='right')
        tk.Label(header, text='Explore and compare groups of similar properties', bg=DARK, fg='white',
                 font=(FONT, 10), padx=12).pack(side='right')

    def create_totals(self):
        frame = tk.Frame(self, bg=LIGHT, padx=10)
        frame.pack(fill='x', pady=(0, 8))
        self.totals = {}
        for column, name in enumerate(['Units', 'Clusters', 'Median price', 'Price range']):
            card = tk.Frame(frame, bg='white', highlightbackground=GRAY, highlightthickness=1,
                            padx=12, pady=5)
            card.grid(row=0, column=column, sticky='ew', padx=4)
            frame.columnconfigure(column, weight=1, uniform='total')
            tk.Label(card, text=name, bg='white', fg='#555555', font=(FONT, 9)).pack(anchor='w')
            value = tk.Label(card, bg='white', fg=DARK, font=(FONT, 13, 'bold'))
            value.pack(anchor='w')
            self.totals[name] = value

    def create_warning(self):
        text = ''
        if any(info['status'] != 'final' for info in self.infos.values()):
            text += 'These results are preliminary. '
        if not self.show_size:
            text += (f'Size check: {self.size_check}. BUA and garden are hidden, '
                     'but they still affect the clusters.')
        if text:
            tk.Label(self, text=text, bg='#fff3cd', fg='#4d3b00', anchor='w',
                     padx=10, pady=6).pack(fill='x')

    def create_filters(self):
        frame = ttk.Frame(self, padding=(10, 8))
        frame.pack(fill='x')

        self.model = tk.StringVar(value=self.final['model'] if self.final else 'K-Means')
        self.setting = tk.StringVar()
        self.cluster = tk.StringVar(value='All')
        self.project = tk.StringVar(value='All')
        self.unit_type = tk.StringVar(value='All')
        self.min_price = tk.StringVar()
        self.max_price = tk.StringVar()

        projects = ['All'] + sorted(self.units['Project'].unique())
        types = ['All'] + sorted(self.units['Unit_Type'].unique())

        self.create_dropdown(frame, 0, 'Model', self.model, list(MODELS), 13, self.change_model)
        self.setting_box = self.create_dropdown(frame, 1, 'Setting', self.setting, [], 24, self.change_clusters)
        self.cluster_box = self.create_dropdown(frame, 2, 'Cluster', self.cluster, ['All'], 7, self.refresh)
        self.create_dropdown(frame, 3, 'Project', self.project, projects, 18, self.refresh)
        self.create_dropdown(frame, 4, 'Unit type', self.unit_type, types, 15, self.refresh)
        self.create_entry(frame, 5, 'Min price (M EGP)', self.min_price)
        self.create_entry(frame, 6, 'Max price (M EGP)', self.max_price)
        ttk.Button(frame, text='Apply', command=self.refresh).grid(row=1, column=7, padx=4)
        ttk.Button(frame, text='Reset filters', command=self.reset).grid(row=1, column=8, padx=4)

    def create_dropdown(self, frame, column, text, variable, values, width, action):
        ttk.Label(frame, text=text).grid(row=0, column=column, sticky='w', padx=4)
        box = ttk.Combobox(frame, textvariable=variable, values=values, width=width, state='readonly')
        box.grid(row=1, column=column, padx=4)
        box.bind('<<ComboboxSelected>>', lambda event: action())
        return box

    def create_entry(self, frame, column, text, variable):
        ttk.Label(frame, text=text).grid(row=0, column=column, sticky='w', padx=4)
        entry = ttk.Entry(frame, textvariable=variable, width=10)
        entry.grid(row=1, column=column, sticky='w', padx=4)
        entry.bind('<Return>', lambda event: self.refresh())

    def create_tabs(self):
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill='both', expand=True, padx=10)
        segments = ttk.Frame(self.tabs, padding=8)
        self.profile_tab = ttk.Frame(self.tabs, padding=8)
        self.map_tab = ttk.Frame(self.tabs, padding=8)
        properties = ttk.Frame(self.tabs, padding=8)
        compare = ttk.Frame(self.tabs, padding=8)
        predict = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(segments, text='Segments')
        self.tabs.add(self.profile_tab, text='Profiles')
        self.tabs.add(self.map_tab, text='Cluster map')
        self.tabs.add(properties, text='Properties')
        self.tabs.add(compare, text='Compare models')
        self.tabs.add(predict, text='Predict a new unit')
        self.create_predict_tab(predict)

        self.summary_table = self.create_table(segments, 5)
        ttk.Label(segments, text='Amenity %: units with an area above 0, out of units where it is recorded. '
                                 '"-" means it is not recorded in that cluster.').pack(anchor='w')
        self.segment_figure, self.segment_canvas = self.create_chart(segments)
        ttk.Label(self.profile_tab, text='Each row is a cluster and the numbers are its real values. Red means higher '
                                         'than all units, blue means lower, and gray means about the same. '
                                         '% columns count units with an area above 0, out of units where it is recorded.',
                  wraplength=self.resize(1100), justify='left').pack(anchor='w')
        self.profile_figure, self.profile_canvas = self.create_chart(self.profile_tab)
        ttk.Label(self.map_tab, text='Blue: units in this cluster that match the filters. Gray: all units. '
                                     f'This 2D view shows {self.variance:.1%} of the variation, so clusters '
                                     'can look closer than they are.').pack(anchor='w')
        self.map_figure, self.map_canvas = self.create_chart(self.map_tab)
        self.tabs.bind('<<NotebookTabChanged>>', lambda event: self.draw_tab())
        top = ttk.Frame(properties)
        top.pack(fill='x')
        ttk.Label(top, text='Click a column name to sort. Double-click a unit to see its details.').pack(side='left')
        ttk.Button(top, text='Save table as CSV', command=self.save_units).pack(side='right')
        self.unit_table = self.create_table(properties, 15, True)
        self.unit_table.bind('<Double-1>', self.open_unit)
        self.unit_table.bind('<Return>', self.open_unit)
        self.compare_table = self.create_table(compare, len(MODELS))
        self.compare_text = ttk.Label(compare, justify='left', wraplength=self.resize(1010))
        self.compare_text.pack(anchor='w', pady=(4, 0))
        self.compare_figure, self.compare_canvas = self.create_chart(compare)

    def create_predict_tab(self, tab):
        if self.predict_error:
            ttk.Label(tab, text="Can't predict new units: " + self.predict_error,
                      wraplength=self.resize(1000), justify='left').pack(anchor='w')
            return

        form = ttk.Frame(tab, padding=(0, 0, 18, 0))
        form.pack(side='left', fill='y')
        result = ttk.Frame(tab)
        result.pack(side='left', fill='both', expand=True)

        self.new_project = tk.StringVar()
        ttk.Label(form, text='Project *').grid(row=0, column=0, sticky='w', pady=2)
        project_box = ttk.Combobox(form, textvariable=self.new_project, values=sorted(self.units['Project'].unique()),
                                   state='readonly', width=24)
        project_box.grid(row=0, column=1, sticky='w', pady=2)
        project_box.bind('<<ComboboxSelected>>', lambda event: self.pick_project())

        self.choices, self.choice_boxes = {}, {}
        for row, (col, name) in enumerate(FORM_CHOICES, start=1):
            ttk.Label(form, text=name).grid(row=row, column=0, sticky='w', pady=2)
            self.choices[col] = tk.StringVar()
            self.choice_boxes[col] = ttk.Combobox(form, textvariable=self.choices[col], state='readonly', width=24)
            self.choice_boxes[col].grid(row=row, column=1, sticky='w', pady=2)

        self.form = {}
        for row, (col, name, required) in enumerate(FORM_FIELDS, start=len(FORM_CHOICES) + 1):
            ttk.Label(form, text=name + (' *' if required else '')).grid(row=row, column=0, sticky='w', pady=2)
            self.form[col] = tk.StringVar()
            entry = ttk.Entry(form, textvariable=self.form[col], width=27)
            entry.grid(row=row, column=1, sticky='w', pady=2)
            entry.bind('<Return>', lambda event: self.predict())
        last = len(FORM_CHOICES) + len(FORM_FIELDS) + 1
        buttons = ttk.Frame(form)
        buttons.grid(row=last, column=0, columnspan=2, sticky='w', pady=(8, 6))
        ttk.Button(buttons, text='Predict cluster', command=self.predict).pack(side='left')
        ttk.Button(buttons, text='Clear', command=self.clear_prediction).pack(side='left', padx=6)
        ttk.Label(form, text=PREDICT_HELP, wraplength=self.resize(330), justify='left',
                  foreground='#555555').grid(row=last + 1, column=0, columnspan=2, sticky='w')

        self.predict_title = tk.Label(result, bg=LIGHT, fg=DARK, font=(FONT, 15, 'bold'), anchor='w')
        self.predict_title.pack(fill='x')
        self.predict_text = ttk.Label(result, wraplength=self.resize(720), justify='left')
        self.predict_text.pack(anchor='w', pady=(2, 8))
        self.predict_table = self.create_table(result, 9)
        ttk.Label(result, text='Most similar units in the same cluster').pack(anchor='w', pady=(8, 2))
        self.similar_table = self.create_table(result, SIMILAR_UNITS)

        self.new_project.set(self.units['Project'].mode()[0])
        self.pick_project()
        self.clear_prediction()

    def pick_project(self):
        for col, (options, common) in project_choices(self.units, self.new_project.get()).items():
            self.choice_boxes[col]['values'] = options
            self.choices[col].set(common)

    def clear_prediction(self):
        for variable in self.form.values():
            variable.set('')
        self.new_unit = None
        self.predict_title.config(text='Enter a new unit and press Predict cluster')
        self.predict_text.config(text='')
        for table in (self.predict_table, self.similar_table):
            table.delete(*table.get_children())
            table['columns'] = []

    def predict(self):
        try:
            values = read_unit({col: variable.get() for col, variable in self.form.items()})
            choices = {col: variable.get() for col, variable in self.choices.items()}
            unit = make_unit(self.examples, self.new_project.get(), choices, values)
        except ValueError as error:
            messagebox.showerror('Check the unit', str(error))
            return
        notes = []
        for col, name in [('Price', 'Price'), ('BUA', 'BUA')]:
            low, high = self.units[col].min(), self.units[col].max()
            if not low <= values[col] <= high:
                scale, unit_name = (1_000_000, 'M EGP') if col == 'Price' else (1, 'sqm')
                notes.append(f'{name} is outside the data ({low / scale:,.1f} - {high / scale:,.1f} {unit_name}), '
                             'so this result may not mean much.')
        self.new_unit = unit
        self.new_point = self.pipeline.transform(unit)[0]
        self.new_notes = notes
        self.show_prediction()

    def show_prediction(self):
        model = self.model.get()
        setting = self.current_setting()
        column = setting['column']
        if (model, column) not in self.rules:
            self.rules[(model, column)] = cluster_rule(model, setting, self.features.to_numpy(),
                                                       self.labels[column].to_numpy(),
                                                       self.infos['GMM'].get('reg_covar', 1e-6))
        cluster = self.rules[(model, column)](self.new_point)
        clusters = self.labels[column]
        members = self.units[clusters == cluster]

        self.predict_title.config(text='Noise: not close to any cluster' if cluster == -1 else f'Cluster {cluster}')
        first = f"{model}, {setting['setting']}. {HOW_PREDICTED[model]}"
        if self.infos[model]['status'] != 'final':
            first += ' The results are preliminary.'
        lines = [first]
        chosen = self.infos[model]['chosen_column']
        if self.final and self.final['model'] == model and self.final['column'] == column:
            lines.append('This is the final model.')
        elif chosen is None:
            lines.append(f'No {model} setting passed its limits, so use this only to compare.')
        elif column != chosen:
            lines.append(f"This isn't the chosen {model} setting.")
        lines += self.new_notes
        self.predict_text.config(text='\n'.join(lines))
        self.fill_table(self.predict_table, describe_unit(self.new_unit, members, self.units, self.show_size))

        distance = ((self.features.loc[members.index].to_numpy() - self.new_point) ** 2).sum(axis=1)
        similar = self.units.loc[members.index[np.argsort(distance, kind='stable')[:SIMILAR_UNITS]]].reset_index()
        columns = [col for col in ['row_id', 'Project', 'Unit_Type', 'Price', 'BUA', 'Garden_Area', 'Land_Area']
                   if col in similar and (self.show_size or col not in SIZE_COLUMNS)]
        self.fill_table(self.similar_table, similar[columns].rename(columns=COLUMNS))

    def create_table(self, parent, height, expand=False):
        frame = ttk.Frame(parent)
        frame.pack(fill='both', expand=expand)
        table = ttk.Treeview(frame, show='headings', height=height)
        table.tag_configure('odd', background=LIGHT)
        scroll_y = ttk.Scrollbar(frame, orient='vertical', command=table.yview)
        scroll_x = ttk.Scrollbar(frame, orient='horizontal', command=table.xview)
        table.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        table.grid(row=0, column=0, sticky='nsew')
        scroll_y.grid(row=0, column=1, sticky='ns')
        scroll_x.grid(row=1, column=0, sticky='ew')
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return table

    def create_chart(self, parent):
        figure = Figure(figsize=(10, 3), layout='constrained')
        canvas = FigureCanvasTkAgg(figure, master=parent)
        canvas.get_tk_widget().pack(fill='both', expand=True, pady=(8, 0))
        return figure, canvas

    def fill_table(self, table, data):
        table.delete(*table.get_children())
        table['columns'] = list(data.columns)
        for name in data.columns:
            table.heading(name, text=name)
            table.column(name, width=self.resize(max(80, len(name) * 8)), anchor='center')
        for number, row in enumerate(data.itertuples(index=False)):
            table.insert('', 'end', values=[format_value(value) for value in row],
                         tags=('odd',) if number % 2 else ())

    def current_setting(self):
        table = self.settings[self.model.get()]
        return table[table['setting'] == self.setting.get()].iloc[0]

    def change_model(self):
        model = self.model.get()
        table = self.settings[model]
        self.setting_box['values'] = list(table['setting'])
        chosen = self.infos[model]['chosen_column']
        if self.final and self.final['model'] == model:
            chosen = self.final['column']
        row = table[table['column'] == chosen] if chosen else table.iloc[0:1]
        if row.empty:
            row = table.iloc[0:1]
        self.setting.set(row['setting'].iloc[0])
        self.change_clusters()

    def change_clusters(self):
        clusters = self.labels[self.current_setting()['column']]
        self.units['cluster'] = clusters
        values = sorted(c for c in clusters.unique() if c != -1)
        self.cluster_box['values'] = ['All'] + [str(c) for c in values] + ([NOISE] if (clusters == -1).any() else [])
        self.cluster.set('All')
        self.refresh()
        if self.new_unit is not None:
            self.show_prediction()

    def reset(self):
        self.cluster.set('All')
        self.project.set('All')
        self.unit_type.set('All')
        self.min_price.set('')
        self.max_price.set('')
        self.sort_column = None
        self.descending = False
        self.refresh()

    def get_prices(self):
        try:
            low = read_price(self.min_price.get())
            high = read_price(self.max_price.get())
            if low is not None and high is not None and low > high:
                raise ValueError
        except ValueError:
            messagebox.showerror('Wrong price', 'Enter prices in million EGP, like 12.5.\n'
                                                "Min price can't be higher than max price.")
            self.min_price.set(self.last_prices[0])
            self.max_price.set(self.last_prices[1])
            return read_price(self.last_prices[0]), read_price(self.last_prices[1])

        self.last_prices = (self.min_price.get(), self.max_price.get())
        return low, high

    def refresh(self):
        low, high = self.get_prices()
        self.filtered = filter_units(self.units, self.cluster.get(), self.project.get(),
                                     self.unit_type.get(), low, high)
        summary = summarize(self.filtered, self.show_size)
        self.fill_table(self.summary_table, summary)
        self.draw_segments(summary)
        self.draw_tab()
        self.show_units()
        self.update_totals()

        text = f'{len(self.filtered):,} of {len(self.units):,} units'
        if len(self.filtered) > MAX_ROWS:
            text += f'. The Properties tab shows the first {MAX_ROWS}'
        model = self.model.get()
        chosen = self.infos[model]['chosen_column']
        if chosen is None:
            text += f'. No {model} result passed its limits'
        elif self.current_setting()['column'] != chosen:
            table = self.settings[model]
            text += f". The chosen {model} setting is {table[table['column'] == chosen]['setting'].iloc[0]}"
        self.status.config(text=text)

    def update_totals(self):
        prices = self.filtered['Price'].dropna() / 1_000_000
        self.totals['Units'].config(text=f'{len(self.filtered):,}')
        clusters = self.filtered.loc[self.filtered['cluster'] != -1, 'cluster'].nunique()
        noise = (self.filtered['cluster'] == -1).sum()
        self.totals['Clusters'].config(text=f'{clusters} + noise' if noise else clusters)
        if prices.empty:
            self.totals['Median price'].config(text='-')
            self.totals['Price range'].config(text='-')
        else:
            self.totals['Median price'].config(text=f'{prices.median():,.2f}M EGP')
            self.totals['Price range'].config(text=f'{prices.min():,.1f}M - {prices.max():,.1f}M EGP')

    def save_units(self):
        name = f"{self.model.get()} {self.setting.get()}".replace(',', '').replace('=', '').replace('.', '_')
        path = filedialog.asksaveasfilename(parent=self, title='Save table', defaultextension='.csv',
                                            initialfile='_'.join(name.split()).lower() + '_units.csv',
                                            filetypes=[('CSV file', '*.csv')])
        if not path:
            return
        data = self.filtered.copy()
        data['cluster'] = data['cluster'].map(cluster_name)
        if not self.show_size:
            data = data.drop(columns=HIDDEN_DETAILS, errors='ignore')
        try:
            data.to_csv(path, index_label='row_id')
        except OSError as error:
            messagebox.showerror("Couldn't save the table",
                                 f'{error}\n\nIf the file is open in another program, close it and try again.')
            return
        messagebox.showinfo('Table saved', f'Saved {len(data):,} units to:\n{path}')

    def draw_tab(self):
        selected = self.tabs.select()
        if selected == str(self.map_tab):
            self.draw_map()
        elif selected == str(self.profile_tab):
            self.draw_profile()

    def draw_profile(self):
        self.profile_figure.clear()
        if self.filtered.empty:
            self.profile_figure.text(0.5, 0.5, 'No units found', ha='center')
            self.profile_canvas.draw()
            return

        shown, note = largest_clusters(self.filtered['cluster'], MAX_PROFILES)
        table = profile(self.filtered[self.filtered['cluster'].isin(shown)], self.units, self.show_size)
        if note:
            self.profile_figure.suptitle(note, fontsize=9)
        base = table.loc['All units']
        difference = table - base
        largest = difference.drop(index='All units').abs().max().replace(0, np.nan)
        colors = (difference / largest).clip(-1, 1).fillna(0)

        ax = self.profile_figure.subplots()
        ax.imshow(colors.to_numpy(dtype=float), cmap=HIGHER_LOWER, vmin=-1, vmax=1, aspect='auto')
        size = 9 if len(table) <= 12 else 7
        for row in range(table.shape[0]):
            for column in range(table.shape[1]):
                value = table.iat[row, column]
                name = table.columns[column]
                if pd.isna(value):
                    text = '-'
                elif 'year' in name:
                    text = f'{value:.0f}'
                elif 'price' in name:
                    text = f'{value:,.2f}'
                elif '%' in name:
                    text = f'{value:.0f}%'
                else:
                    text = f'{value:,.0f}' if abs(value) >= 99.95 else f'{value:,.1f}'
                ax.text(column, row, text, ha='center', va='center', fontsize=size, color='#222222')
        ax.set_xticks(range(table.shape[1]), table.columns, fontsize=9)
        ax.set_yticks(range(table.shape[0]), [str(name) for name in table.index], fontsize=size)
        ax.xaxis.tick_top()
        ax.axhline(table.shape[0] - 1.5, color='#555555', lw=1)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        self.profile_canvas.draw()

    def show_units(self):
        data = self.filtered.reset_index()
        if self.sort_column:
            data = data.sort_values(self.sort_column, ascending=not self.descending, kind='stable')
        columns = [col for col in COLUMNS if col in data and (self.show_size or col not in SIZE_COLUMNS)]
        data = data[columns].head(MAX_ROWS).copy()
        data['cluster'] = data['cluster'].map(cluster_name).astype(str)
        self.fill_table(self.unit_table, data.rename(columns=COLUMNS))
        for col in columns:
            name = COLUMNS[col]
            if col == self.sort_column:
                name += ' ▼' if self.descending else ' ▲'
            self.unit_table.heading(COLUMNS[col], text=name, command=lambda col=col: self.sort_units(col))

    def sort_units(self, column):
        self.descending = column == self.sort_column and not self.descending
        self.sort_column = column
        self.show_units()

    def open_unit(self, event):
        if event.type == tk.EventType.ButtonPress:
            row = self.unit_table.identify_row(event.y)
        else:
            row = self.unit_table.focus()
        if not row:
            return

        row_id = int(self.unit_table.item(row)['values'][0])
        unit = self.units.loc[row_id].dropna()
        if not self.show_size:
            unit = unit.drop(HIDDEN_DETAILS, errors='ignore')
        details = pd.DataFrame({
            'Detail': [COLUMNS.get(col, col.replace('_', ' ')) for col in unit.index],
            'Value': [cluster_name(value) if col == 'cluster' else value for col, value in unit.items()],
        })

        window = tk.Toplevel(self)
        window.title(f'Unit {row_id}')
        window.geometry(f'{self.resize(520)}x{self.resize(480)}')
        window.configure(bg=LIGHT)
        window.transient(self)
        tk.Label(window, text=f"Unit {row_id} - Cluster {cluster_name(unit['cluster'])}", bg=LIGHT, fg=DARK,
                 font=(FONT, 13, 'bold'), pady=8).pack()
        table = self.create_table(window, 14, True)
        self.fill_table(table, details)
        table.column('Detail', width=self.resize(260), anchor='w')
        table.column('Value', width=self.resize(220), anchor='w')
        window.bind('<Escape>', lambda event: window.destroy())
        window.focus_set()

    def draw_map(self):
        self.map_figure.clear()
        clusters, note = largest_clusters(self.filtered['cluster'], MAX_MAPS)
        if not clusters:
            self.map_figure.text(0.5, 0.5, 'No units found', ha='center')
        else:
            columns = min(len(clusters), 5)
            rows = (len(clusters) + columns - 1) // columns
            axes = self.map_figure.subplots(rows, columns, sharex=True, sharey=True, squeeze=False).flatten()
            for ax, cluster in zip(axes, clusters):
                ids = self.filtered.index[self.filtered['cluster'] == cluster]
                ax.scatter(self.points['x'], self.points['y'], s=5, color=GRAY, linewidths=0)
                ax.scatter(self.points.loc[ids, 'x'], self.points.loc[ids, 'y'], s=8, color=BLUE, linewidths=0)
                name = NOISE if cluster == -1 else f'Cluster {cluster}'
                ax.set_title(f'{name} ({len(ids):,})', fontsize=10 if len(clusters) <= 10 else 8)
                ax.set(xticks=[], yticks=[])
            for ax in axes[len(clusters):]:
                ax.axis('off')
            if note:
                self.map_figure.suptitle(note, fontsize=9)
            self.map_figure.supxlabel('PCA 1', fontsize=9)
            self.map_figure.supylabel('PCA 2', fontsize=9)
        self.map_canvas.draw()

    def draw_segments(self, summary):
        self.segment_figure.clear()
        if summary.empty:
            self.segment_figure.text(0.5, 0.5, 'No units found', ha='center')
        else:
            left, right = self.segment_figure.subplots(1, 2)
            self.draw_bars(left, summary, 'Units', 'Units in each cluster', 'Units')
            self.draw_bars(right, summary, 'Median price (M)', 'Median price in each cluster', 'Million EGP')
        self.segment_canvas.draw()

    def draw_bars(self, ax, summary, column, title, label):
        names = summary['Cluster'].astype(str)
        bars = ax.bar(names, summary[column].fillna(0), color=BLUE, width=0.6)
        if len(summary) <= 12:
            ax.bar_label(bars, labels=[format_value(value) for value in summary[column]], padding=3)
        ax.set(title=title, xlabel='Cluster', ylabel=label)
        ax.tick_params(axis='x', labelsize=8 if len(summary) > 12 else 10, rotation=90 if len(summary) > 12 else 0)
        ax.margins(y=0.35)
        ax.spines[['top', 'right']].set_visible(False)

    def draw_comparison(self):
        table, better = compare_models(self.settings, self.infos)
        self.fill_table(self.compare_table, table)

        agreement = model_agreement(self.labels, self.infos, self.final['model'] if self.final else None)
        lines = []
        if better:
            lines.append('Better on each score (models with no noise): '
                         + ', '.join(f'{score}: {model}' for score, model in better.items())
                         + '. Silhouette and Calinski-Harabasz: higher is better. Davies-Bouldin: lower is better.')
        noisy = table.loc[table['Noise %'] > 0, 'Model'].tolist() if 'Noise %' in table else []
        if noisy:
            lines.append(f"{', '.join(noisy)} {'is' if len(noisy) == 1 else 'are'} left out of that line, "
                         'because the scores leave out noise units. Check the Noise % too.')
        if agreement:
            lines.append('Agreement between chosen results (ARI, without noise units): '
                         + ', '.join(f'{first} - {second}: {format_value(round(value, 2))}'
                                     for (first, second), value in agreement.items()))
        else:
            lines.append('Agreement between chosen results (ARI): needs at least 2 models with a chosen result.')
        for model, info in self.infos.items():
            scores = self.settings[model]
            chosen = scores[scores['column'] == info['chosen_column']]
            if model in NEWER_MODELS and not chosen.empty and chosen['stability_ari_min'].iloc[0] < MIN_STABILITY:
                lines.append(f"{model}'s clusters change with other random seeds (stability "
                             f"{chosen['stability_ari_min'].iloc[0]:.2f}, the limit for K-Means and GMM is {MIN_STABILITY}).")
        if self.final:
            lines.append(f"Final model: {self.final['model']}, {self.final['setting']} ({self.final['status']}). "
                         'The reasons are in notebooks/model_selection.ipynb.')
        self.compare_text.config(text='\n'.join(lines))

        left, right = self.compare_figure.subplots(1, 2)
        for (model, color, marker) in [('K-Means', BLUE, 'o'), ('Agglomerative', ORANGE, 's'), ('GMM', AQUA, '^'),
                                       ('Bayesian GMM', PURPLE, 'D')]:
            data = self.settings[model].sort_values('n_clusters')
            left.plot(data['n_clusters'], data['silhouette'], color=color, marker=marker, lw=2,
                      markersize=7, label=model)
        left.set(title='Silhouette by number of clusters', xlabel='Clusters', ylabel='Silhouette')
        left.legend(frameon=False, loc='center left', bbox_to_anchor=(1, 0.5))

        for model, color in [('DBSCAN', BLUE), ('HDBSCAN', ORANGE)]:
            data = self.settings[model]
            right.scatter(data['noise_ratio'] * 100, data['silhouette'], s=36, color=color, label=model)
            best = data[data['column'] == self.infos[model]['chosen_column']]
            right.scatter(best['noise_ratio'] * 100, best['silhouette'], s=140, facecolors='none',
                          edgecolors=DARK, linewidths=2, label='Chosen' if model == 'HDBSCAN' else None)
        right.set(title='DBSCAN and HDBSCAN settings', xlabel='Noise %', ylabel='Silhouette (no noise)')
        right.legend(frameon=False, loc='center left', bbox_to_anchor=(1, 0.5))

        for ax in (left, right):
            ax.grid(color='#eeeeee')
            ax.spines[['top', 'right']].set_visible(False)
        self.compare_canvas.draw()


def sharpen_text():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


def main():
    sharpen_text()
    try:
        data = load_data()
    except (OSError, ValueError, KeyError) as error:
        window = tk.Tk()
        window.withdraw()
        messagebox.showerror("Can't open the GUI", str(error))
        window.destroy()
        return
    App(*data).mainloop()


if __name__ == '__main__':
    main()
