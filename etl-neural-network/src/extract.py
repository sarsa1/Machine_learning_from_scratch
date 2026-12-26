import requests
import pandas as pd


def extract(URL):
    data = {
        "hourly" : "temperature_2m,relative_humidity_2m,dew_point_2m,surface_pressure,pressure_msl,cloud_cover,cloud_cover_low,wind_speed_10m,wind_direction_10m,precipitation",
        "latitude": 52.52,
        "longitude": 13.41,
        "start_date": "2023-02-02",
        "end_date": "2026-12-17",
    }
    try:
        respuesta = requests.get(URL, params = data, timeout=5)
        respuesta.raise_for_status()
        respuesta = respuesta.json()
        response = pd.DataFrame(respuesta["hourly"])

    except requests.HTTPError as e:
        print(f'HTTP error: {e.response.status_code}')
        return None
    except requests.Timeout:
        print('Requested time out')
        return None
    except requests.RequestException as e:
        print(f'Petition error: {e}')
        return None   

    return response






