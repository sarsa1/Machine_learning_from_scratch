import pandas as pd
import numpy as np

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
    df['wind_direction_10m'] = round(df['wind_direction_10m'] * (np.pi / 180), 2)
    print(f'{length} rows were removed.')
    return df










    

