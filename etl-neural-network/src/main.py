from extract import extract
from transform import transform

url = 'https://historical-forecast-api.open-meteo.com/v1/forecast'

if __name__ == '__main__':
    data = transform(extract(url))
    print(data.head())
    

