import sqlite3
from pathlib import Path

# We are going to load de data in a sqlite database, better for learning, easier to use.
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "weather.db"

COLUMNS = [
    "time", "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "surface_pressure", "pressure_msl", "cloud_cover", "cloud_cover_low",
    "wind_speed_10m", "wind_direction_10m", "precipitation",
]


def load(df, db_path=DB_PATH):

    connection = sqlite3.connect(db_path)
    try:
        
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS weather(
                time TEXT PRIMARY KEY NOT NULL,
                temperature_2m REAL NOT NULL,
                relative_humidity_2m REAL NOT NULL,
                dew_point_2m REAL NOT NULL,
                surface_pressure REAL NOT NULL,
                pressure_msl REAL NOT NULL,
                cloud_cover REAL NOT NULL,
                cloud_cover_low REAL NOT NULL,
                wind_speed_10m REAL NOT NULL,
                wind_direction_10m REAL NOT NULL,
                precipitation INTEGER NOT NULL
            )
        """)
        data = df.copy()
        data['time'] = data['time'].dt.strftime('%Y-%m-%dT%H:%M:%SZ')

        rows = list(data[COLUMNS].itertuples(index=False, name=None))

        placeholders = ", ".join("?" * len(COLUMNS))
        cursor.executemany(
            f"INSERT OR REPLACE INTO weather ({', '.join(COLUMNS)}) VALUES ({placeholders})",
            rows)

        connection.commit()


    finally:
        connection.close()
