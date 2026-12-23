"""LlamaPool gives a free slot first to a call for the picture that slot still holds."""

import asyncio

from image_detection.llm import ModelServerDown
from image_detection.service import LlamaPool


class Server:
    """A llama-server's slots: a call for a picture that no free slot holds has to encode it."""

    def __init__(self, slots, down=False):
        self.url, self.down = "fake", down
        self.slots = [[None, 0, False] for _ in range(slots)]  # picture, last used, busy
        self.encodes = self.clock = 0

    async def ask(self, picture):
        if self.down:
            raise ModelServerDown("down")
        free = [s for s in self.slots if not s[2]]
        assert free, "more calls than slots"
        slot = next((s for s in free if s[0] == picture), None)
        if slot is None:
            slot = min(free, key=lambda s: s[1])
            self.encodes += 1
        slot[0], slot[2] = picture, True
        await asyncio.sleep(0.001)
        self.clock += 1
        slot[1], slot[2] = self.clock, False
        return picture


def idle(pool):
    return not any(pool.busy) and not pool._waiting and not pool._running


def test_each_picture_is_encoded_about_once():
    async def main(servers, questions):
        cl = [Server(2) for _ in range(servers)]
        pool = LlamaPool(cl, 2)
        gate = asyncio.Semaphore(6 * servers)  # pictures under way, as a run admits them

        async def picture(p):
            async with gate:
                await asyncio.gather(*(pool.call(lambda c: c.ask(p), p) for _ in range(questions)))

        await asyncio.wait_for(asyncio.gather(*(picture(f"p{i}") for i in range(40))), 20)
        assert idle(pool)
        return sum(c.encodes for c in cl) / 40

    assert asyncio.run(main(1, 1)) == 1
    assert asyncio.run(main(1, 2)) <= 1.2  # 2.0 when calls simply went in order
    assert asyncio.run(main(1, 3)) <= 1.2
    assert asyncio.run(main(2, 3)) <= 1.3


def test_no_slot_stays_idle_for_one_picture():
    async def main():
        pool = LlamaPool([Server(2)], 2)
        most = 0

        async def ask(c):
            nonlocal most
            most = max(most, pool.busy[0])
            return await c.ask("p")

        await asyncio.wait_for(asyncio.gather(*(pool.call(ask, "p") for _ in range(4))), 5)
        assert most == 2 and idle(pool)

    asyncio.run(main())


def test_a_call_cancelled_while_waiting_never_costs_a_slot():
    async def main():
        pool = LlamaPool([Server(1)], 1)
        first = await pool._acquire(set(), "a")
        waiting = [asyncio.create_task(pool.call(lambda c: c.ask("b"), "b")) for _ in range(2)]
        await asyncio.sleep(0)
        waiting[0].cancel()  # cancelled, but its task has not run yet when the slot is freed
        pool._release(first, "a")
        assert await asyncio.wait_for(waiting[1], 5) == "b"
        # and the other order: given the slot, then cancelled before it could use it
        first = await pool._acquire(set(), "a")
        late = asyncio.create_task(pool.call(lambda c: c.ask("c"), "c"))
        await asyncio.sleep(0)
        pool._release(first, "a")
        late.cancel()
        await asyncio.gather(late, waiting[0], return_exceptions=True)
        assert late.cancelled() and idle(pool)
        assert await asyncio.wait_for(pool.call(lambda c: c.ask("d"), "d"), 5) == "d"

    asyncio.run(main())


def test_no_call_starts_while_the_run_is_paused():
    async def main():
        pool, go, started = LlamaPool([Server(1)], 1), asyncio.Event(), []

        async def ask(c):
            started.append(1)
            return await c.ask("p")

        calls = [asyncio.create_task(pool.call(ask, "p", go)) for _ in range(3)]
        await asyncio.sleep(0.02)
        assert not started and idle(pool)  # the slots are free for another run
        assert await asyncio.wait_for(pool.call(lambda c: c.ask("other"), "other"), 5) == "other"
        go.set()
        assert await asyncio.wait_for(asyncio.gather(*calls), 5) == ["p"] * 3

    asyncio.run(main())


def test_a_picture_moves_to_another_server_when_its_own_goes_down():
    async def main():
        cl = [Server(1), Server(1)]
        pool = LlamaPool(cl, 1)
        await pool.call(lambda c: c.ask("p"), "p")
        assert pool._holds[0] == ["p"]
        cl[0].down = True
        assert await asyncio.wait_for(pool.call(lambda c: c.ask("p"), "p"), 5) == "p"
        assert cl[1].encodes == 1 and idle(pool)

    asyncio.run(main())


def test_a_down_mark_that_runs_out_while_slots_are_given_out(monkeypatch):
    """The clock is read once per pick: a server coming back halfway must not lose the call."""
    from image_detection import service

    async def main():
        pool = LlamaPool([Server(1), Server(1)], 1)
        busy = await pool._acquire({1}, "a")
        now = [100.0]
        monkeypatch.setattr(service, "time", type("T", (), {"monotonic": staticmethod(lambda: now.__setitem__(0, now[0] + 1) or now[0])}))
        pool._down_until = [101.5, 1000.0]  # both marked; the first runs out between two reads
        assert await asyncio.wait_for(pool.call(lambda c: c.ask("b"), "b"), 5) == "b"
        pool._release(busy, "a")
        assert idle(pool)

    asyncio.run(main())


def test_a_call_without_a_picture_does_not_wait_for_a_whole_search():
    async def main():
        pool, done = LlamaPool([Server(1)], 1), []

        async def one(key, name):
            await pool.call(lambda c: c.ask(name), key)
            done.append(name)

        search = [asyncio.create_task(one(p, p)) for p in ("a", "b", "c") for _ in range(8)]
        await asyncio.sleep(0)
        texts = [asyncio.create_task(one(None, "text")) for _ in range(6)]
        await asyncio.wait_for(asyncio.gather(*search, *texts), 5)
        assert done.index("text") <= 2
        # and they take turns: many of them do not stop the search either
        assert all(x != "text" or y != "text" for x, y in zip(done, done[1:]))
        assert idle(pool)

    asyncio.run(main())


def test_a_call_held_by_a_pause_may_use_every_server_again():
    async def main():
        cl = [Server(1, down=True), Server(1)]
        pool, go = LlamaPool(cl, 1), asyncio.Event()
        go.set()
        slow = await pool._acquire({0}, "x")  # the healthy server is busy
        call = asyncio.create_task(pool.call(lambda c: c.ask("p"), "p", go))
        await asyncio.sleep(0.01)  # failed on the first server, waits for the second
        go.clear()
        pool._release(slow, "x")
        await asyncio.sleep(0.01)
        cl[0].down, cl[1].down = False, True  # they swap during the pause
        pool._down_until = [0.0, 0.0]
        go.set()
        assert await asyncio.wait_for(call, 5) == "p" and idle(pool)

    asyncio.run(main())
