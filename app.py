"""Веб-приложение: живой скан лидара с фильтрацией.

Запуск на ПК (симулятор):
    python app.py

Запуск на Raspberry Pi 5 с реальным лидаром:
    python app.py --source serial --port /dev/ttyUSB0

Открыть: http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from filters import FilterConfig, ScanFilter
from sim import SimLidar

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

state = {
    "cfg": FilterConfig(),
    "version": 0,
    "source": "sim",
    "clients": set(),
    "last_error": None,
}


def _pack(angles: np.ndarray, ranges: np.ndarray) -> list[list[float]]:
    if len(angles) == 0:
        return []
    return [
        [round(float(a), 2), round(float(r), 3)]
        for a, r in zip(angles, ranges)
        if np.isfinite(r)
    ]


async def _broadcast(message: str) -> None:
    dead = []
    for ws in list(state["clients"]):
        try:
            await ws.send_text(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        state["clients"].discard(ws)


async def _producer(source, loop_dt: float) -> None:
    cfg: FilterConfig = state["cfg"]
    version = state["version"]
    filt = ScanFilter(cfg)
    frame = 0

    while True:
        started = time.perf_counter()
        try:
            if state["source"] == "serial":
                angles, ranges = await asyncio.to_thread(source.scan)
            else:
                angles, ranges = source.scan()
        except Exception as exc:  # железо отвалилось — не падаем
            state["last_error"] = repr(exc)
            await asyncio.sleep(0.5)
            continue

        if state["version"] != version:
            cfg = state["cfg"]
            version = state["version"]
            fresh = ScanFilter(cfg)
            fresh.inherit_history(filt)
            filt = fresh

        raw = _pack(angles, ranges)
        a, r = filt.apply(angles, ranges)
        points = _pack(a, r)

        frame += 1
        payload = json.dumps(
            {
                "type": "scan",
                "frame": frame,
                "t": time.time(),
                "raw": raw,
                "pts": points,
                "stats": {
                    "raw": len(raw),
                    "filtered": len(points),
                    "proc_ms": round((time.perf_counter() - started) * 1000, 2),
                },
                "error": state["last_error"],
            },
            separators=(",", ":"),
        )
        await _broadcast(payload)

        elapsed = time.perf_counter() - started
        await asyncio.sleep(max(0.001, loop_dt - elapsed))


@asynccontextmanager
async def lifespan(app: FastAPI):
    source = app.state.source
    task = asyncio.create_task(_producer(source, app.state.loop_dt))
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    state["clients"].add(ws)
    try:
        await ws.send_text(
            json.dumps(
                {
                    "type": "hello",
                    "cfg": state["cfg"].as_dict(),
                    "source": state["source"],
                }
            )
        )
        while True:
            text = await ws.receive_text()
            data = json.loads(text)
            if data.get("type") == "cfg":
                state["cfg"] = FilterConfig.from_dict(data.get("cfg", {}))
                state["version"] += 1
                fresh = json.dumps(
                    {"type": "cfg", "cfg": state["cfg"].as_dict()},
                    separators=(",", ":"),
                )
                await _broadcast(fresh)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        state["clients"].discard(ws)


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def main() -> None:
    parser = argparse.ArgumentParser(description="LiDAR live map")
    parser.add_argument("--source", choices=["sim", "serial"], default="sim")
    parser.add_argument("--port", default="COM3", help="последовательный порт (serial)")
    parser.add_argument("--baud", type=int, default=230400)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--http-port", type=int, default=8000)
    parser.add_argument("--rate", type=float, default=10.0, help="частота кадров, Гц")
    parser.add_argument("--open", action="store_true", help="открыть браузер")
    parser.add_argument("--dump-serial", type=float, default=0.0, help="сек. записи сырого дампа")
    args = parser.parse_args()

    state["source"] = args.source
    if args.source == "sim":
        source = SimLidar(points_per_scan=400)
    else:
        from driver_tmini import TminiLidar, dump_raw

        if args.dump_serial > 0:
            dump_raw(args.port, args.baud, args.dump_serial, "serial_dump.hex")
            return
        source = TminiLidar(args.port, baudrate=args.baud)

    app.state.source = source
    app.state.loop_dt = 1.0 / max(1.0, args.rate)

    url = f"http://127.0.0.1:{args.http_port}"
    print(f"LiDAR live: {url}  (source={args.source})")
    if args.open:
        webbrowser.open(url)
    uvicorn.run(app, host=args.host, port=args.http_port, log_level="warning")


if __name__ == "__main__":
    main()
