import ctypes
import hashlib
import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
CLEANED_FILE = ROOT / 'data' / 'clean' / 'cleaned_data.csv'
FEATURES_FILE = ROOT / 'data' / 'clean' / 'prepared_features.csv'
RAW_FILE = ROOT / 'data' / 'realestate dataset.csv'
RESULTS_DIR = ROOT / 'results'

MODELS = {'K-Means': 'kmeans', 'Agglomerative': 'agglomerative'}
MAX_ROWS = 500
MIN_BUA_MATCH = 0.95
BLUE = '#2a78d6'
ORANGE = '#eb6834'
DARK = '#1f3a5f'
LIGHT = '#f4f6f9'
GRAY = '#d5d9df'
FONT = 'Segoe UI'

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


def file_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def result_files(name):
    return [RESULTS_DIR / f'{name}_{part}' for part in ['labels.csv', 'scores.csv', 'info.json']]


def check_sizes(units):
    raw = pd.read_csv(RAW_FILE, usecols=['Model'], low_memory=False).loc[units.index]
    size = pd.to_numeric(raw['Model'].str.extract(r'(\d{2,3}(?:\.\d+)?)\s*$')[0], errors='coerce')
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


def load_data():
    files = [CLEANED_FILE, FEATURES_FILE, RAW_FILE]
    for name in MODELS.values():
        files += result_files(name)
    missing = [file.name for file in files if not file.exists()]
    if missing:
        raise ValueError('Missing files: ' + ', '.join(missing) +
                         '\n\nPull the latest data and run kmeans.ipynb and agglomerative.ipynb.')

    features_hash = file_hash(FEATURES_FILE)
    cleaned_hash = file_hash(CLEANED_FILE)
    units = pd.read_csv(CLEANED_FILE, index_col='row_id')
    missing = [col for col in REQUIRED_COLUMNS if col not in units]
    if missing:
        raise ValueError('Missing columns in cleaned_data.csv: ' + ', '.join(missing))

    labels, scores, infos = [], [], {}
    for model, name in MODELS.items():
        labels_file, scores_file, info_file = result_files(name)
        info = json.loads(info_file.read_text(encoding='utf-8'))
        if info['features_hash'] != features_hash or info['cleaned_hash'] != cleaned_hash:
            raise ValueError(f'The data has changed since the {model} results were saved.'
                             f'\n\nRun {name}.ipynb again.')
        model_labels = pd.read_csv(labels_file, index_col='row_id')
        if not units.index.is_unique or not units.index.equals(model_labels.index):
            raise ValueError(f"The {model} labels don't match the units.\n\nRun {name}.ipynb again.")
        labels.append(model_labels)
        scores.append(pd.read_csv(scores_file))
        infos[model] = info

    for col in ['Project', 'Park_or_Cluster', 'Phase_or_Stage', 'Unit_Type']:
        units[col] = units[col].fillna('Not recorded').astype(str)
    size_check = check_sizes(units)
    return units, pd.concat(labels, axis=1), pd.concat(scores, ignore_index=True), infos, size_check


def make_map():
    features = pd.read_csv(FEATURES_FILE, index_col='row_id')
    pca = PCA(n_components=2, random_state=42)
    points = pd.DataFrame(pca.fit_transform(features), index=features.index, columns=['x', 'y'])
    return points, pca.explained_variance_ratio_.sum()


def filter_units(units, cluster='All', project='All', unit_type='All', low=None, high=None):
    data = units
    if cluster != 'All':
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
    for cluster, group in data.groupby('cluster'):
        row = {
            'Cluster': cluster,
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


def compare_models(scores, infos):
    rows = []
    for model, info in infos.items():
        best = scores[(scores['model'] == model) & (scores['k'] == info['chosen_k'])].iloc[0]
        rows.append({
            'Model': model,
            'Chosen k': info['chosen_k'],
            'Silhouette': round(best['silhouette'], 3),
            'Davies-Bouldin': round(best['davies_bouldin'], 3),
            'Calinski-Harabasz': round(best['calinski_harabasz'], 1),
            'Smallest cluster': int(best['smallest_cluster']),
        })
    table = pd.DataFrame(rows)
    better = {'Silhouette': table.loc[table['Silhouette'].idxmax(), 'Model'],
              'Davies-Bouldin': table.loc[table['Davies-Bouldin'].idxmin(), 'Model'],
              'Calinski-Harabasz': table.loc[table['Calinski-Harabasz'].idxmax(), 'Model']}
    return table, better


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
    def __init__(self, units, labels, scores, infos, size_check):
        super().__init__()
        self.units = units
        self.labels = labels
        self.scores = scores
        self.infos = infos
        self.size_check = size_check
        self.show_size = size_check == 'no swap found'
        self.sort_column = None
        self.descending = False
        self.last_prices = ('', '')
        self.points, self.variance = make_map()
        self.zoom = max(1, self.winfo_fpixels('1i') / 96)

        self.title('Housing Market Segmentation')
        width = min(self.resize(1200), self.winfo_screenwidth() - self.resize(40))
        height = min(self.resize(760), self.winfo_screenheight() - self.resize(100))
        self.geometry(f'{width}x{height}')
        self.minsize(min(width, self.resize(1050)), min(height, self.resize(600)))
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
        tk.Label(header, text='Explore and compare groups of similar properties', bg=DARK, fg='white',
                 font=(FONT, 10)).pack(side='right')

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

        self.model = tk.StringVar(value='K-Means')
        self.k = tk.StringVar()
        self.cluster = tk.StringVar(value='All')
        self.project = tk.StringVar(value='All')
        self.unit_type = tk.StringVar(value='All')
        self.min_price = tk.StringVar()
        self.max_price = tk.StringVar()

        projects = ['All'] + sorted(self.units['Project'].unique())
        types = ['All'] + sorted(self.units['Unit_Type'].unique())

        self.create_dropdown(frame, 0, 'Model', self.model, list(MODELS), 13, self.change_model)
        self.k_box = self.create_dropdown(frame, 1, 'k', self.k, [], 4, self.change_clusters)
        self.cluster_box = self.create_dropdown(frame, 2, 'Cluster', self.cluster, ['All'], 6, self.refresh)
        self.create_dropdown(frame, 3, 'Project', self.project, projects, 22, self.refresh)
        self.create_dropdown(frame, 4, 'Unit type', self.unit_type, types, 18, self.refresh)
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
        entry = ttk.Entry(frame, textvariable=variable, width=12)
        entry.grid(row=1, column=column, sticky='w', padx=4)
        entry.bind('<Return>', lambda event: self.refresh())

    def create_tabs(self):
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill='both', expand=True, padx=10)
        segments = ttk.Frame(self.tabs, padding=8)
        self.map_tab = ttk.Frame(self.tabs, padding=8)
        properties = ttk.Frame(self.tabs, padding=8)
        compare = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(segments, text='Segments')
        self.tabs.add(self.map_tab, text='Cluster map')
        self.tabs.add(properties, text='Properties')
        self.tabs.add(compare, text='Compare models')

        self.summary_table = self.create_table(segments, 5)
        ttk.Label(segments, text='Amenity %: units with an area above 0, out of units where it is recorded. '
                                 '"-" means it is not recorded in that cluster.').pack(anchor='w')
        self.segment_figure, self.segment_canvas = self.create_chart(segments)
        ttk.Label(self.map_tab, text='Blue: units in this cluster that match the filters. Gray: all units. '
                                     f'This 2D view shows {self.variance:.1%} of the variation, so clusters '
                                     'can look closer than they are.').pack(anchor='w')
        self.map_figure, self.map_canvas = self.create_chart(self.map_tab)
        self.tabs.bind('<<NotebookTabChanged>>', lambda event: self.draw_map())
        ttk.Label(properties, text='Click a column name to sort. Double-click a unit to see its details.').pack(anchor='w')
        self.unit_table = self.create_table(properties, 15, True)
        self.unit_table.bind('<Double-1>', self.open_unit)
        self.unit_table.bind('<Return>', self.open_unit)
        self.compare_table = self.create_table(compare, 3)
        self.compare_text = ttk.Label(compare, justify='left')
        self.compare_text.pack(anchor='w', pady=(4, 0))
        self.compare_figure, self.compare_canvas = self.create_chart(compare)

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

    def change_model(self):
        model = self.model.get()
        k_values = sorted(self.scores.loc[self.scores['model'] == model, 'k'])
        self.k_box['values'] = [str(k) for k in k_values]
        self.k.set(str(self.infos[model]['chosen_k']))
        self.change_clusters()

    def change_clusters(self):
        k = int(self.k.get())
        self.units['cluster'] = self.labels[f'{MODELS[self.model.get()]}_k{k}']
        self.cluster_box['values'] = ['All'] + [str(number) for number in range(k)]
        self.cluster.set('All')
        self.refresh()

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
        self.draw_map()
        self.show_units()
        self.update_totals()

        text = f'{len(self.filtered):,} of {len(self.units):,} units'
        if len(self.filtered) > MAX_ROWS:
            text += f'. The Properties tab shows the first {MAX_ROWS}'
        chosen_k = self.infos[self.model.get()]['chosen_k']
        if int(self.k.get()) != chosen_k:
            text += f'. The chosen k for {self.model.get()} is {chosen_k}'
        self.status.config(text=text)

    def update_totals(self):
        prices = self.filtered['Price'].dropna() / 1_000_000
        self.totals['Units'].config(text=f'{len(self.filtered):,}')
        self.totals['Clusters'].config(text=self.filtered['cluster'].nunique())
        if prices.empty:
            self.totals['Median price'].config(text='-')
            self.totals['Price range'].config(text='-')
        else:
            self.totals['Median price'].config(text=f'{prices.median():,.2f}M EGP')
            self.totals['Price range'].config(text=f'{prices.min():,.1f}M - {prices.max():,.1f}M EGP')

    def show_units(self):
        data = self.filtered.reset_index()
        if self.sort_column:
            data = data.sort_values(self.sort_column, ascending=not self.descending, kind='stable')
        columns = [col for col in COLUMNS if col in data and (self.show_size or col not in SIZE_COLUMNS)]
        self.fill_table(self.unit_table, data[columns].head(MAX_ROWS).rename(columns=COLUMNS))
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
            'Value': unit.values,
        })

        window = tk.Toplevel(self)
        window.title(f'Unit {row_id}')
        window.geometry(f'{self.resize(520)}x{self.resize(480)}')
        window.configure(bg=LIGHT)
        window.transient(self)
        tk.Label(window, text=f"Unit {row_id} - Cluster {unit['cluster']}", bg=LIGHT, fg=DARK,
                 font=(FONT, 13, 'bold'), pady=8).pack()
        table = self.create_table(window, 14, True)
        self.fill_table(table, details)
        table.column('Detail', width=self.resize(260), anchor='w')
        table.column('Value', width=self.resize(220), anchor='w')
        window.bind('<Escape>', lambda event: window.destroy())
        window.focus_set()

    def draw_map(self):
        if self.tabs.select() != str(self.map_tab):
            return
        self.map_figure.clear()
        clusters = sorted(self.filtered['cluster'].unique())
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
                ax.set_title(f'Cluster {cluster} ({len(ids):,})', fontsize=10)
                ax.set(xticks=[], yticks=[])
            for ax in axes[len(clusters):]:
                ax.axis('off')
            self.map_figure.supxlabel('PCA 1', fontsize=9)
            self.map_figure.supylabel('PCA 2', fontsize=9)
        self.map_canvas.draw_idle()

    def draw_segments(self, summary):
        self.segment_figure.clear()
        if summary.empty:
            self.segment_figure.text(0.5, 0.5, 'No units found', ha='center')
        else:
            left, right = self.segment_figure.subplots(1, 2)
            self.draw_bars(left, summary, 'Units', 'Units in each cluster', 'Units')
            self.draw_bars(right, summary, 'Median price (M)', 'Median price in each cluster', 'Million EGP')
        self.segment_canvas.draw_idle()

    def draw_bars(self, ax, summary, column, title, label):
        bars = ax.bar(summary['Cluster'].astype(str), summary[column].fillna(0), color=BLUE, width=0.6)
        ax.bar_label(bars, labels=[format_value(value) for value in summary[column]], padding=3)
        ax.set(title=title, xlabel='Cluster', ylabel=label)
        ax.margins(y=0.35)
        ax.spines[['top', 'right']].set_visible(False)

    def draw_comparison(self):
        table, better = compare_models(self.scores, self.infos)
        self.fill_table(self.compare_table, table)

        kmeans_labels = self.labels[f"kmeans_k{self.infos['K-Means']['chosen_k']}"]
        agglo_labels = self.labels[f"agglomerative_k{self.infos['Agglomerative']['chosen_k']}"]
        agreement = adjusted_rand_score(kmeans_labels, agglo_labels)
        self.compare_text.config(text=(
            "Better model on each score (using each model's chosen k): "
            + ', '.join(f'{score}: {model}' for score, model in better.items())
            + f'.\nAgreement between the two models (ARI): {agreement:.3f}. '
            'Silhouette and Calinski-Harabasz: higher is better. Davies-Bouldin: lower is better.'))

        left, right = self.compare_figure.subplots(1, 2)
        for (model, data), color, marker in zip(self.scores.groupby('model', sort=False),
                                                [BLUE, ORANGE], ['o', 's']):
            right.plot(data['k'], data['silhouette'], color=color, marker=marker, lw=2,
                       markersize=8, label=model)
            if model == 'K-Means':
                left.plot(data['k'], data['inertia'], color=color, marker=marker, lw=2, markersize=8)
        left.set(title='Elbow method (K-Means)', xlabel='k', ylabel='Inertia')
        right.set(title='Silhouette score', xlabel='k', ylabel='Silhouette')

        for ax in (left, right):
            ax.set_xticks(sorted(self.scores['k'].unique()))
            ax.grid(color='#eeeeee')
            ax.spines[['top', 'right']].set_visible(False)
        right.legend(frameon=False, loc='center left', bbox_to_anchor=(1, 0.5))
        self.compare_canvas.draw_idle()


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
