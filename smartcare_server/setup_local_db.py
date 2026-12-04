"""Create local DB credentials without printing or replacing existing secrets."""
from pathlib import Path
import secrets
from urllib.parse import quote

from dotenv import dotenv_values, set_key

def main():
    path = Path(__file__).parent / '.env'
    path.touch(exist_ok=True)
    values = dotenv_values(path)
    defaults = {'POSTGRES_USER': 'smartcare', 'POSTGRES_DB': 'smartcare',
                'POSTGRES_PASSWORD': secrets.token_urlsafe(32)}
    for name, default in defaults.items():
        if not values.get(name):
            values[name] = default
            set_key(path, name, default, quote_mode='never')
    if not values.get('DATABASE_URL'):
        url = ('postgresql+psycopg://' + quote(values['POSTGRES_USER'], safe='') + ':'
               + quote(values['POSTGRES_PASSWORD'], safe='') + '@127.0.0.1:55432/'
               + quote(values['POSTGRES_DB'], safe=''))
        set_key(path, 'DATABASE_URL', url, quote_mode='never')
    print('Local credentials saved in .env (password not displayed).')
    print('PostgreSQL endpoint: 127.0.0.1:55432')

if __name__ == '__main__': main()
