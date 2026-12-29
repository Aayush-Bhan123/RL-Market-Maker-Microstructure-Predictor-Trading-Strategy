"""A strategy must quote on the newest book, however slowly it quotes."""
import asyncio

import pytest
import websockets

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
                    await asyncio.sleep(0.05)      # about ten updates arrive meanwhile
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
