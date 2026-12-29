"""A strategy must quote on the newest book, however slowly it quotes. The exchange must notice
when it leaves."""

import asyncio
import json

import pytest

websockets = pytest.importorskip("websockets")
pytest.importorskip("requests")
from src.strategies.strategy_client import StrategyClient


def test_a_slow_strategy_skips_to_the_newest_update():
    async def scenario():
        sent = 0

        async def feed(ws):
            nonlocal sent
            for sent in range(1, 101):
                await ws.send(str(sent))
                await asyncio.sleep(0.005)

        behind = []
        async with websockets.serve(feed, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
                async for message in StrategyClient._newest(ws):
                    behind.append(sent - int(message))
                    await asyncio.sleep(0.05)  # about ten updates arrive meanwhile
        return behind

    behind = asyncio.run(asyncio.wait_for(scenario(), 20))
    assert len(behind) >= 5
    assert max(behind) <= 3


def test_a_lost_connection_is_reported():
    class Lost:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise ConnectionError("gone")

    async def scenario():
        async for _ in StrategyClient._newest(Lost()):
            pass

    with pytest.raises(ConnectionError, match="gone"):
        asyncio.run(asyncio.wait_for(scenario(), 5))


def test_the_exchange_forgets_a_client_that_left_and_can_then_stop():
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    from src.interface.trading_interface import TradingInterface

    async def scenario():
        ui = TradingInterface()
        server = uvicorn.Server(uvicorn.Config(ui.app, port=0, log_level="error"))
        running = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        url = f"ws://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/ws"

        async with websockets.connect(f"{url}/md") as book, websockets.connect(f"{url}/fills/mm"):
            updates = [json.loads(await book.recv()) for _ in range(3)]
            assert len(ui.md_subscribers) == len(ui.fill_subscribers["mm"]) == 1
        while ui.md_subscribers or ui.fill_subscribers["mm"]:
            await asyncio.sleep(0.01)

        async with websockets.connect(f"{url}/md") as staying:
            await staying.recv()
            server.should_exit = True  # what Ctrl+C does; it used to wait forever here
            await running
        return updates

    updates = asyncio.run(asyncio.wait_for(scenario(), 20))
    assert all(update["mid"] for update in updates[1:])
