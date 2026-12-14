"""
Regression test: wait_chain must invoke chained wait strategies positionally
like wait_combine and BaseRetrying._run_wait so plain WaitBaseT callables
whose parameter is not named retry_state do not crash with TypeError.
"""
from tenacity import Retrying, stop_after_attempt, wait_chain, wait_fixed


def test_wait_chain_accepts_plain_callable_wait_strategy() -> None:
    sleeps: list[float] = []
    r = Retrying(
        stop=stop_after_attempt(4),
        wait=wait_chain(lambda rs: 0.25, lambda state: state.attempt_number * 0.5, wait_fixed(2.0)),
        sleep=sleeps.append,
    )
    attempts = 0

    def fn() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 4:
            raise ValueError("retry")
        return "ok"

    assert r(fn) == "ok"
    assert sleeps == [0.25, 1.0, 2.0]
