"""
Regression test: Concurrent asyncio tasks sharing an AsyncRetrying instance
must isolate per-iteration IterState and async-for RetryCallState rather than
sharing threading.local() / instance attributes across tasks.
"""
import asyncio

import pytest

from tenacity import AsyncRetrying, RetryError, stop_after_attempt, wait_fixed
from tenacity.asyncio import retry_if_exception


def test_concurrent_async_retrying_with_async_after_does_not_swallow_exception() -> None:
    async def run() -> None:
        async def slow_after(rs) -> None:
            await asyncio.sleep(0.02)

        retrying = AsyncRetrying(
            stop=stop_after_attempt(3),
            wait=wait_fixed(0.005),
            after=slow_after,
        )
        counts = {"A": 0, "B": 0}

        async def work(tid: str, fail_n: int) -> str:
            async def fn() -> str:
                counts[tid] += 1
                if counts[tid] <= fail_n:
                    raise ValueError(f"{tid}-{counts[tid]}")
                return f"ok-{tid}"
            return await retrying(fn)

        # Run once first to ensure any parent context state is populated
        assert await retrying(lambda: "warmup") == "warmup"

        t_a = asyncio.create_task(work("A", 1))
        await asyncio.sleep(0.005)
        t_b = asyncio.create_task(work("B", 0))
        res_a, res_b = await asyncio.gather(t_a, t_b)
        assert res_a == "ok-A"
        assert res_b == "ok-B"
        assert counts == {"A": 2, "B": 1}

    asyncio.run(run())


def test_concurrent_async_retrying_with_async_retry_predicate() -> None:
    async def run() -> None:
        async def pred(exc: BaseException) -> bool:
            await asyncio.sleep(0.02)
            return isinstance(exc, ValueError)

        retrying = AsyncRetrying(
            stop=stop_after_attempt(2),
            wait=wait_fixed(0.005),
            retry=retry_if_exception(pred),
        )
        counts = {"A": 0, "B": 0}

        async def work(tid: str, fail_n: int) -> str:
            async def fn() -> str:
                counts[tid] += 1
                if counts[tid] <= fail_n:
                    raise ValueError(f"{tid}-{counts[tid]}")
                return f"ok-{tid}"
            return await retrying(fn)

        t_a = asyncio.create_task(work("A", 5))
        await asyncio.sleep(0.005)
        t_b = asyncio.create_task(work("B", 0))
        res_a, res_b = await asyncio.gather(t_a, t_b, return_exceptions=True)
        assert isinstance(res_a, RetryError)
        assert res_b == "ok-B"
        assert counts == {"A": 2, "B": 1}

    asyncio.run(run())


def test_concurrent_async_for_retrying_isolates_retry_state() -> None:
    async def run() -> None:
        retrying = AsyncRetrying(stop=stop_after_attempt(3), wait=wait_fixed(0.005))
        counts = {"A": 0, "B": 0}

        async def work(tid: str, fail_n: int) -> str:
            async for attempt in retrying:
                with attempt:
                    counts[tid] += 1
                    if tid == "A":
                        await asyncio.sleep(0.02)
                    if counts[tid] <= fail_n:
                        raise ValueError(f"{tid}-{counts[tid]}")
            return f"ok-{tid}"

        t_a = asyncio.create_task(work("A", 2))
        await asyncio.sleep(0.005)
        t_b = asyncio.create_task(work("B", 0))
        res_a, res_b = await asyncio.gather(t_a, t_b)
        assert res_a == "ok-A"
        assert res_b == "ok-B"
        assert counts == {"A": 3, "B": 1}

    asyncio.run(run())
