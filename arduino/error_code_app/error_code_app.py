"""아두이노 버튼 → 아이폰 에러코드 화면 + ntfy 푸시.

노트북에서 실행하면
1) 아두이노 USB 시리얼에서 ANOMALY:* / RESET 신호를 읽고
2) 같은 와이파이의 아이폰 사파리 화면(http://<노트북IP>:8790)에 에러코드를 크게 띄우고
3) .env의 NTFY_TOPIC이 있으면 ntfy 푸시 알림도 보낸다.

에러코드는 washer-simulator(codex/washer-error-codes)의 버튼별 코드와 같다.
"""
import argparse
import json
import os
import queue
import socket
import threading
import time
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# 아두이노 신호 → (에러코드, 설명, 버튼)
CODES = {
    'ANOMALY:COIN': ('S01', '금속 충돌음', 'D2'),
    'ANOMALY:IMPACT': ('UE', '탈수 중 세탁물 쏠림', 'D5'),
    'ANOMALY:RATTLE': ('S03', '덜덜 진동', 'D6'),
    'ANOMALY:SQUEAK': ('S04', '끙끙 마찰음', 'D7'),
    'ANOMALY:WATER': ('IE', '급수 불량', 'D9'),
}

state = {'code': '', 'label': '정상', 'button': '', 'at': '', 'serial': '연결 안 됨', 'history': []}
lock = threading.Lock()
listeners: list[queue.Queue] = []


def load_env(path: Path) -> None:
    """KEY=VALUE 형식만 읽는다. 이미 있는 환경변수는 덮어쓰지 않는다."""
    if not path.exists():
        return
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('8.8.8.8', 80))  # 실제로 보내지 않고 나가는 인터페이스만 고른다
            return s.getsockname()[0]
    except OSError:
        return '127.0.0.1'


def broadcast() -> None:
    with lock:
        data = json.dumps(state, ensure_ascii=False)
        for q in list(listeners):
            q.put(data)


def send_ntfy(code: str, label: str, button: str, page_url: str) -> None:
    topic = os.getenv('NTFY_TOPIC')
    if not topic:
        return
    body = {
        'topic': topic,
        'title': f'세탁기 에러 {code}',
        'message': f'{label} ({button} 버튼)',
        'tags': ['warning'],
        'priority': 4,
        'click': page_url,
    }
    headers = {'Content-Type': 'application/json'}
    if os.getenv('NTFY_TOKEN'):
        headers['Authorization'] = 'Bearer ' + os.environ['NTFY_TOKEN']
    server = os.getenv('NTFY_SERVER', 'https://ntfy.sh').rstrip('/')
    try:
        req = urllib.request.Request(server + '/', json.dumps(body).encode(), headers, method='POST')
        urllib.request.urlopen(req, timeout=5).close()
        print(f'[ntfy] 전송 완료: {code}')
    except Exception as exc:  # 푸시 실패해도 화면 표시는 계속한다
        print(f'[ntfy] 전송 실패(화면 표시는 계속): {exc}')


def handle_signal(signal: str, page_url: str, push: bool) -> bool:
    signal = signal.strip().upper()
    now = datetime.now().strftime('%H:%M:%S')
    if signal == 'RESET':
        with lock:
            state.update(code='', label='정상', button='D4', at=now)
        print(f'[{now}] RESET → 정상')
        broadcast()
        return True
    if signal not in CODES:
        return False
    code, label, button = CODES[signal]
    with lock:
        state.update(code=code, label=label, button=button, at=now)
        state['history'] = ([{'code': code, 'label': label, 'at': now}] + state['history'])[:5]
    print(f'[{now}] {signal} → {code} {label}')
    broadcast()
    if push:
        threading.Thread(target=send_ntfy, args=(code, label, button, page_url), daemon=True).start()
    return True


def find_port(preferred: str | None) -> str | None:
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    if preferred:
        return preferred if any(p.device == preferred for p in ports) else None
    for p in ports:
        text = f'{p.description} {p.manufacturer or ""}'.lower()
        if any(k in text for k in ('arduino', 'ch340', 'usb serial', 'usb-serial', 'mega')):
            return p.device
    return None


def serial_loop(preferred: str | None, page_url: str, push: bool) -> None:
    import serial
    while True:
        port = find_port(preferred)
        if not port:
            with lock:
                state['serial'] = '아두이노 찾는 중'
            broadcast()
            time.sleep(2)
            continue
        try:
            with serial.Serial(port, 9600, timeout=1) as ser:
                with lock:
                    state['serial'] = f'{port} 연결됨'
                print(f'[serial] {port} 연결됨')
                broadcast()
                while True:
                    line = ser.readline().decode(errors='ignore').strip()
                    if line:
                        handle_signal(line, page_url, push)
        except Exception as exc:
            print(f'[serial] {port} 끊김/열기 실패: {exc}')
            with lock:
                state['serial'] = f'{port} 끊김 (다른 프로그램이 포트를 쓰는지 확인)'
            broadcast()
            time.sleep(2)


def make_handler(page_url: str, push: bool):
    html = (HERE / 'index.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_body(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == '/':
                self.send_body(200, html, 'text/html; charset=utf-8')
            elif path == '/state':
                with lock:
                    body = json.dumps(state, ensure_ascii=False).encode()
                self.send_body(200, body, 'application/json; charset=utf-8')
            elif path == '/events':
                self.stream_events()
            else:
                self.send_body(404, b'not found', 'text/plain')

        def do_POST(self):
            # 아두이노 없이 테스트: POST /press?signal=ANOMALY:COIN
            url = urlparse(self.path)
            if url.path != '/press':
                self.send_body(404, b'not found', 'text/plain')
                return
            signal = parse_qs(url.query).get('signal', [''])[0]
            if handle_signal(signal, page_url, push):
                self.send_body(200, b'ok', 'text/plain')
            else:
                self.send_body(400, '알 수 없는 신호'.encode(), 'text/plain; charset=utf-8')

        def stream_events(self):
            q: queue.Queue = queue.Queue()
            with lock:
                listeners.append(q)
                first = json.dumps(state, ensure_ascii=False)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(f'data: {first}\n\n'.encode())
                self.wfile.flush()
                while True:
                    try:
                        data = q.get(timeout=15)
                        self.wfile.write(f'data: {data}\n\n'.encode())
                    except queue.Empty:
                        self.wfile.write(b': ping\n\n')  # 연결 유지
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                with lock:
                    if q in listeners:
                        listeners.remove(q)

    return Handler


def main() -> None:
    import sys
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description='아두이노 버튼 → 아이폰 에러코드 화면')
    parser.add_argument('--port', help='시리얼 포트 (예: COM3). 생략하면 자동으로 찾음')
    parser.add_argument('--http-port', type=int, default=8790)
    parser.add_argument('--no-serial', action='store_true', help='아두이노 없이 화면만 (POST /press 로 테스트)')
    parser.add_argument('--no-push', action='store_true', help='ntfy 푸시 보내지 않음')
    args = parser.parse_args()

    load_env(ROOT / '.env')
    page_url = f'http://{lan_ip()}:{args.http_port}'
    push = not args.no_push and bool(os.getenv('NTFY_TOPIC'))

    if args.no_serial:
        state['serial'] = '테스트 모드 (아두이노 없음)'
    else:
        threading.Thread(target=serial_loop, args=(args.port, page_url, push), daemon=True).start()

    server = ThreadingHTTPServer(('0.0.0.0', args.http_port), make_handler(page_url, push))
    server.daemon_threads = True
    print(f'아이폰 사파리에서 열기: {page_url}')
    print(f'ntfy 푸시: {"켜짐" if push else "꺼짐 (.env에 NTFY_TOPIC 없음 또는 --no-push)"}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
