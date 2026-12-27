from extract import extract
from transform import transform
from load import load
import logging

url = 'https://historical-forecast-api.open-meteo.com/v1/forecast'
logger = logging.getLogger(__name__)



def main():
   
    data = extract(url)

    if data is None:
        print('The data extracted is None.')
        return None

    transformed_data = transform(data)
    
    load(transformed_data)


if __name__ == '__main__':
     
    logging.basicConfig(               # solo una vez, en el punto de entrada
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()

    
