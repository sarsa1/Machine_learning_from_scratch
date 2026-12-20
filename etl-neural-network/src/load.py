import sqlite3
from pathlib import Path

# We are going to load de data in a sqlite database, better for learning, easier to use.
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "weather.db"

def load(df, db_path=DB_PATH):

    connection = sqlite3.connect(db_path)
    try:
        
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS weather(
                time TEXT PRIMARY KEY NOT NULL,
                temperature_2m REAL NOT NULL, 
                relative_humidity_2m REAL NOT NULL,
                precipitation INTEGER NOT NULL
            )
        """)
        data = df.copy()
        data['time'] = data['time'].dt.strftime('%Y-%m-%dT%H:%M:%SZ')

        rows = list(data[["time", "temperature_2m", "relative_humidity_2m", "precipitation"]].itertuples(index=False, name=None))

        cursor.executemany(
        "INSERT OR REPLACE INTO weather VALUES (?, ?, ?, ?) "
       , rows)

        connection.commit()


    finally:
        connection.close()
