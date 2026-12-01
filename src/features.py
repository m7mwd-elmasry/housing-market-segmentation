"""Step 2 - Encoding + scaling -> final feature matrix.
Outputs: data/features/feature_matrix.csv, models/preprocessor.joblib"""
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
NUM_FEATURES = ['log_area', 'log_price_per_sqm', 'log_land', 'log_outdoor']
CAT_FEATURES = ['property_type', 'region']

def add_numeric_features(df):
    """price is implied by area x price_per_sqm, so it is NOT a separate feature (avoids collinearity)."""
    out = df.copy()
    out['log_area'] = np.log(out['area'])
    out['log_price_per_sqm'] = np.log(out['price_per_sqm'])
    out['log_land'] = np.log1p(out['land_area'])
    out['log_outdoor'] = np.log1p(out['outdoor_area'])
    return out

def build_preprocessor():
    return ColumnTransformer([
        ('num', StandardScaler(), NUM_FEATURES),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_FEATURES)])

def main():
    (ROOT/'data'/'features').mkdir(parents=True, exist_ok=True)
    (ROOT/'models').mkdir(parents=True, exist_ok=True)
    df = add_numeric_features(pd.read_csv(ROOT/'data'/'clean'/'units_clean.csv'))
    pre = build_preprocessor()
    X = pre.fit_transform(df[NUM_FEATURES + CAT_FEATURES])
    names = [n.split('__', 1)[1] for n in pre.get_feature_names_out()]
    pd.DataFrame(X, columns=names).to_csv(ROOT/'data'/'features'/'feature_matrix.csv', index=False)
    joblib.dump(pre, ROOT/'models'/'preprocessor.joblib')
    print('Feature matrix:', X.shape); print('Columns:', names)
    print('Before encoding: 2 categorical + 4 numeric -> after: %d columns' % len(names))

if __name__ == '__main__':
    main()
