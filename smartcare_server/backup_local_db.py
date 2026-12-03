"""Write a PostgreSQL custom-format backup without exposing credentials."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess

from dotenv import dotenv_values

def main():
    root = Path(__file__).parent
    config = dotenv_values(root / '.env')
    folder = root / 'backups'; folder.mkdir(exist_ok=True)
    target = folder / ('smartcare-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.dump')
    partial = target.with_suffix('.partial')
    with partial.open('xb') as output:
        subprocess.run(['docker', 'compose', 'exec', '-T', 'db', 'pg_dump', '-U',
            config.get('POSTGRES_USER', 'smartcare'), '-d', config.get('POSTGRES_DB', 'smartcare'), '-Fc'],
            cwd=root, stdout=output, stderr=subprocess.PIPE, check=True, timeout=60)
    partial.replace(target)
    print('Backup saved:', target.name, target.stat().st_size, 'bytes')

if __name__ == '__main__': main()
