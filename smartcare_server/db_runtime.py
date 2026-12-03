"""Psycopg async requires a selector loop on Windows."""
import asyncio
import selectors
import sys

def loop_factory():
    if sys.platform == 'win32':
        return asyncio.SelectorEventLoop(selectors.SelectSelector())
    return asyncio.new_event_loop()
