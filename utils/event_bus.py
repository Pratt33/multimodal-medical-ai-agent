import asyncio
from typing import Set
from fastapi import WebSocket

_clients: Set[WebSocket] = set()
_lock = asyncio.Lock()
_ws_loop: asyncio.AbstractEventLoop | None = None

async def connect(websocket: WebSocket) -> None:
    """Register a new websocket client."""
    global _ws_loop
    _ws_loop = asyncio.get_running_loop()
    async with _lock:
        _clients.add(websocket)

async def disconnect(websocket: WebSocket) -> None:
    """Unregister a websocket client."""
    async with _lock:
        _clients.discard(websocket)

async def _safe_send(websocket: WebSocket, event: dict) -> None:
    try:
        await websocket.send_json(event)
    except Exception:
        # If send fails, remove the client
        async with _lock:
            _clients.discard(websocket)

async def _broadcast_on_current_loop(event: dict) -> None:
    """Broadcast assuming caller is on websocket event loop."""
    # Make a snapshot of clients to avoid holding lock while scheduling sends
    async with _lock:
        clients = list(_clients)

    for ws in clients:
        # Schedule safe sends concurrently
        asyncio.create_task(_safe_send(ws, event))

async def broadcast_event(event: dict) -> None:
    """
    Broadcast a JSON event to all connected websocket clients.

    Event must be a dict with the following keys:
      - event: STRING
      - node: STRING
      - status: 'idle' | 'active' | 'success' | 'error'
      - message: STRING
      - timestamp: ISO string

    This function is non-blocking from the caller's perspective: it schedules
    send tasks for each client and returns immediately.
    """
    global _ws_loop
    target_loop = _ws_loop
    if target_loop is None or target_loop.is_closed():
        # No active websocket loop yet; best effort no-op.
        return

    current_loop = asyncio.get_running_loop()
    if current_loop is target_loop:
        await _broadcast_on_current_loop(event)
        return

    # Called from a different loop/thread (e.g., sync FastAPI endpoint worker).
    # Hop execution to the websocket loop safely.
    fut = asyncio.run_coroutine_threadsafe(_broadcast_on_current_loop(event), target_loop)
    try:
        fut.result(timeout=2)
    except Exception:
        # Do not raise to callers; flow visualization should never break main processing.
        pass
