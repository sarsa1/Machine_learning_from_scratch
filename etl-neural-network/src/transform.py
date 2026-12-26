import pandas as pd

def transform(df):
    if df is None:
        print('There´s some attribute that is None')
        return None
    df = df.copy()
    length = len(df) - len(df.dropna())
    df = df.dropna()
    df['time'] = pd.to_datetime(df['time'])
    df['precipitation'] = df['precipitation'] > 0
    df['precipitation'] = df['precipitation'].astype(int)
    print(f'{length} rows were removed.')
    return df










    

