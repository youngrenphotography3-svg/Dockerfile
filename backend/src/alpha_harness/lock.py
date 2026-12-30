"""The password in front of the whole app, when it is hosted.

On your own machine nothing else can reach the app, so there is no lock. On a public address
anyone could, and the signed-in BRAIN session would answer them. So on a public host the app
is **locked until a password is set**: a missing ``HARNESS_PASSWORD`` closes it rather than
leaving it open, and says so on the page.

One shared password, typed once per browser. What the browser keeps is a cookie holding an
expiry and its signature, never the password, and the signing key is derived from the
password: changing the password signs every browser out.

Plain ASGI rather than ``@app.middleware``, because that one never sees the telemetry socket.
"""

import asyncio
import hashlib
import hmac
import html
import time
from collections import deque
from typing import TYPE_CHECKING
from urllib.parse import parse_qs

from starlette.requests import HTTPConnection, Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse

if TYPE_CHECKING:
    from starlette.responses import Response
    from starlette.types import ASGIApp, Receive, Scope, Send

UNLOCK_PATH = "/unlock"
COOKIE = "harness_unlock"
COOKIE_SECONDS = 30 * 24 * 3600
#: Shorter is refused: this is the only thing between the internet and the account.
MIN_LENGTH = 12
#: Wrong passwords accepted per window, from everyone together. An address is not counted
#: apart, because behind a proxy the caller can write its own. A browser already unlocked is
#: not affected.
MAX_FAILURES = 10
FAILURE_WINDOW = 300.0
#: A form holding one password has no reason to be larger.
MAX_FORM_BYTES = 4096

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex"><title>Alpha Harness</title>
<style>
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:#0d0e10;
color:#e8e9ec;font:16px/1.5 system-ui,sans-serif}}
main{{width:min(22rem,calc(100vw - 3rem))}}h1{{font-size:1.25rem;margin:0 0 1rem}}
label{{display:block;margin-bottom:.4rem}}
input,button{{box-sizing:border-box;width:100%;padding:.7rem;border-radius:6px;font:inherit}}
input{{background:#17181b;color:inherit;border:1px solid #5b5e66;margin-bottom:.75rem}}
button{{background:#e8e9ec;color:#0d0e10;border:0;cursor:pointer}}
[role=alert]{{color:#ffb4a8}}
</style></head><body><main><h1>Alpha Harness</h1>{body}</main></body></html>"""

FORM = """{alert}<form method="post" action="/unlock">
<label for="password">Harness password</label>
<input id="password" name="password" type="password" autocomplete="current-password"
 required autofocus><button>Unlock</button></form>"""


def _page(body: str, status: int) -> Response:
    return HTMLResponse(
        PAGE.format(body=body),
        status_code=status,
        headers={
            "Cache-Control": "no-store",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
        },
    )


def _form(status: int, problem: str = "") -> Response:
    alert = f'<p role="alert">{html.escape(problem)}</p>' if problem else ""
    return _page(FORM.format(alert=alert), status)


def _is_page(request: HTTPConnection) -> bool:
    return request.scope.get("method") == "GET" and not request.url.path.startswith(("/api", "/ws"))


class HarnessLock:
    """Refuses everything, HTTP and WebSocket, from a browser that has not been unlocked."""

    def __init__(self, app: ASGIApp, *, password: str | None, hosted: bool) -> None:
        self.app = app
        self.hosted = hosted
        self.password = password or ""
        self.enabled = hosted or bool(password)
        #: Why nobody can get in, when the lock has no usable password.
        self.unusable = self.enabled and len(self.password) < MIN_LENGTH
        # Slow on purpose, and once: a stolen cookie must not make the password cheap to guess.
        self._key = (
            hashlib.scrypt(
                self.password.encode(), salt=b"alpha-harness/unlock", n=2**14, r=8, p=1, dklen=32
            )
            if self.enabled
            else b""
        )
        self._failures: deque[float] = deque()

    # -- the cookie ------------------------------------------------------

    def _sign(self, expires: str) -> str:
        return hmac.new(self._key, expires.encode(), hashlib.sha256).hexdigest()

    def issue(self) -> str:
        expires = str(int(time.time()) + COOKIE_SECONDS)
        return f"{expires}.{self._sign(expires)}"

    def accepts(self, cookie: str | None) -> bool:
        if self.unusable or not cookie:
            return False
        expires, _, signature = cookie.partition(".")
        # Signature first: only a value this app wrote is ever read as a number. As bytes,
        # because ``compare_digest`` refuses text that is not ASCII.
        if not hmac.compare_digest(signature.encode(), self._sign(expires).encode()):
            return False
        return int(expires) > time.time()

    # -- requests --------------------------------------------------------

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self.enabled or scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        connection = HTTPConnection(scope)
        if self.accepts(connection.cookies.get(COOKIE)):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 1008})
            return
        response = await self._answer(Request(scope, receive))
        await response(scope, receive, send)

    async def _answer(self, request: Request) -> Response:
        if self.unusable:
            if _is_page(request):
                return _page(
                    "<p>Locked: no usable password is set.</p><p>In Railway, add the variable "
                    f"<b>HARNESS_PASSWORD</b> with at least {MIN_LENGTH} characters, then "
                    "deploy again.</p>",
                    503,
                )
        elif request.method == "POST" and request.url.path == UNLOCK_PATH:
            return await self._unlock(request)
        elif _is_page(request):
            return _form(401)
        return JSONResponse(
            {
                "detail": {
                    "code": "harness_locked",
                    "message": "Alpha Harness is locked. Reload the page and type its password.",
                }
            },
            status_code=401,
        )

    def _throttled(self) -> bool:
        cutoff = time.monotonic() - FAILURE_WINDOW
        while self._failures and self._failures[0] < cutoff:
            self._failures.popleft()
        return len(self._failures) >= MAX_FAILURES

    async def _unlock(self, request: Request) -> Response:
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_FORM_BYTES:
                return _form(413, "That is too long to be the password.")
        # After the body, with no pause between here and the count: many sent at once cannot all
        # be let past before the first is counted.
        if self._throttled():
            return _form(429, "Too many wrong passwords. Wait five minutes, then try again.")
        typed = parse_qs(body.decode("utf-8", "replace")).get("password", [""])[0]
        if not hmac.compare_digest(typed.encode(), self.password.encode()):
            self._failures.append(time.monotonic())
            await asyncio.sleep(0.5)
            return _form(401, "That is not the password.")
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(
            COOKIE,
            self.issue(),
            max_age=COOKIE_SECONDS,
            httponly=True,
            secure=self.hosted,
            # Lax, not Strict: a link from the Railway dashboard should open the app unlocked.
            samesite="lax",
        )
        return response
