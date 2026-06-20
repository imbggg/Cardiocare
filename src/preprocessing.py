from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

preprocess_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median'))
])

def preprocess(df):

    df = df.copy()
    df = df.drop_duplicates()
    df = df.dropna(axis=1, how='all')
   
    return df