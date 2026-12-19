import pandas as pd

def transform(df):
    df = df.copy()
    df = df.dropna()
    df['time'] = pd.to_datetime(df['time'])
    df['precipitation'] = df['precipitation'] > 0
    df['precipitation'] = df['precipitation'].astype(int)
    
    return df










    

