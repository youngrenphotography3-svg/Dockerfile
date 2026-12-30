# ruff: noqa: S101, S105, T201  -- a test file asserts, and its password is made up
"""The hosted app's password: closed by default, for sockets as well as pages."""

import asyncio
from typing import Any

from alpha_harness.lock import COOKIE, MAX_FAILURES, HarnessLock

PASSWORD = "correct horse battery"


async def inner(scope: Any, receive: Any, send: Any) -> None:
    if scope["type"] == "websocket":
        await receive()
        await send({"type": "websocket.accept"})
        return
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"inside"})


def call(
    lock: HarnessLock,
    path: str = "/",
    method: str = "GET",
    cookie: str | None = None,
    body: bytes = b"",
    kind: str = "http",
) -> tuple[Any, dict[str, str], bytes]:
    """``(status or first socket message, headers, body)`` of one request."""
    headers = [(b"host", b"x")] + ([(b"cookie", f"{COOKIE}={cookie}".encode())] if cookie else [])
    scope = {
        "type": kind,
        "method": method,
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": headers,
        "scheme": "http",
        "server": ("x", 80),
    }
    sent: list[Any] = []

    async def receive() -> Any:
        if kind == "websocket":
            return {"type": "websocket.connect"}
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: Any) -> None:
        sent.append(message)

    asyncio.run(lock(scope, receive, send))
    if kind == "websocket":
        return sent[0]["type"], {}, b""
    head = {k.decode(): v.decode() for k, v in sent[0]["headers"]}
    return sent[0]["status"], head, b"".join(m.get("body", b"") for m in sent[1:])


def hosted(password: str | None = PASSWORD) -> HarnessLock:
    return HarnessLock(inner, password=password, hosted=True)


def test_local_app_without_a_password_is_not_locked() -> None:
    lock = HarnessLock(inner, password=None, hosted=False)
    assert call(lock, "/api/health")[2] == b"inside"


def test_hosted_app_is_closed_without_the_cookie() -> None:
    lock = hosted()
    status, _, body = call(lock, "/")
    assert status == 401 and b"<form" in body
    for path in ("/api/health", "/api/auth/login"):
        for method in ("GET", "POST"):
            status, _, body = call(lock, path, method)
            assert status == 401 and b"harness_locked" in body
    assert call(lock, "/ws", kind="websocket")[0] == "websocket.close"


def test_hosted_app_without_a_usable_password_stays_closed() -> None:
    for password in (None, "", "short"):
        lock = hosted(password)
        assert call(lock, "/")[0] == 503
        assert call(lock, "/api/health")[0] == 401
        form = f"password={password or ''}".encode()
        assert call(lock, "/unlock", "POST", body=form)[0] == 401
        assert call(lock, "/api/health", cookie=lock.issue())[0] == 401


def test_the_password_opens_pages_and_the_socket() -> None:
    lock = hosted()
    status, head, _ = call(lock, "/unlock", "POST", body=b"password=correct+horse+battery")
    assert status == 303 and head["location"] == "/"
    jar = head["set-cookie"]
    assert "HttpOnly" in jar and "Secure" in jar and PASSWORD not in jar
    cookie = jar.split(";")[0].removeprefix(f"{COOKIE}=")
    assert call(lock, "/api/health", cookie=cookie)[2] == b"inside"
    assert call(lock, "/ws", cookie=cookie, kind="websocket")[0] == "websocket.accept"
    # A changed password signs that browser out.
    assert call(hosted("another long password"), "/api/health", cookie=cookie)[0] == 401


def test_forged_and_expired_cookies_are_refused() -> None:
    lock = hosted()
    expires, signature = lock.issue().split(".")
    old = f"1.{lock._sign('1')}"
    for cookie in (f"{int(expires) + 1}.{signature}", old, "x", ".", "é.é", expires):
        assert not lock.accepts(cookie), cookie


def test_guessing_is_cut_off_but_open_browsers_stay_open() -> None:
    lock = hosted()
    cookie = lock.issue()
    lock._failures.extend([float("inf")] * (MAX_FAILURES - 1))
    assert call(lock, "/unlock", "POST", body=b"password=wrong")[0] == 401
    right = b"password=correct+horse+battery"
    assert call(lock, "/unlock", "POST", body=right)[0] == 429
    assert call(lock, "/api/health", cookie=cookie)[0] == 200


def test_an_oversized_form_is_refused() -> None:
    assert call(hosted(), "/unlock", "POST", body=b"password=" + b"x" * 5000)[0] == 413


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
