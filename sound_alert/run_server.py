"""Start the local-only API with a Windows-compatible database event loop."""
import uvicorn

if __name__ == '__main__':
    uvicorn.run('server:app', host='127.0.0.1', port=8000,
                loop='db_runtime:loop_factory', ws_max_size=320000, ws_max_queue=4)
