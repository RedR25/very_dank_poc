"""
Threads scraper PoC — raw Chrome DevTools Protocol + Gaussian-humanized interactions.

Setup:
    1) pip install websockets jmespath parsel nested_lookup
    2) Launch Chrome with remote debugging in a separate terminal (use the
       same profile dir the Playwright PoC and client.py use, so a one-time
       login to threads.net is shared):
        /Applications/Google\\ Chrome.app/Contents/MacOS/Google\\ Chrome \\
            --remote-debugging-port=9222 \\
            --user-data-dir=./profiles/threads
    3) python threads_cdp.py https://www.threads.net/@zuck/post/<id>

Why CDP instead of Playwright: attaching to a user-launched Chrome avoids the
navigator.webdriver flag and several automation fingerprints Playwright sets even
in stealth mode. We drive Input.dispatchMouseEvent directly.
"""

import asyncio
import itertools
import json
import math
import random
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass

import jmespath
import websockets
from nested_lookup import nested_lookup
from parsel import Selector


@dataclass
class Persona:
    action_pause_mu: float = 1.8
    action_pause_sd: float = 0.6
    mouse_step_mu: float = 0.016
    mouse_step_sd: float = 0.004
    scroll_burst_mu: float = 5.0
    scroll_burst_sd: float = 1.5
    scroll_intra_mu: float = 0.110
    scroll_intra_sd: float = 0.030
    scroll_delta_mu: float = 420.0
    scroll_delta_sd: float = 140.0
    scroll_pause_mu: float = 2.2
    scroll_pause_sd: float = 0.9
    click_jitter_sd: float = 3.0
    overshoot_sd: float = 4.0


def gauss(mean: float, sd: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, random.gauss(mean, sd)))


def min_jerk_profile(n: int) -> list[float]:
    # 10t^3 - 15t^4 + 6t^5 — minimum-jerk trajectory matches human reaching kinematics
    if n < 2:
        return [1.0]
    return [10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5 for t in (i / (n - 1) for i in range(n))]


def cubic_bezier(p0, p1, p2, p3, t):
    u = 1 - t
    return (
        u ** 3 * p0[0] + 3 * u ** 2 * t * p1[0] + 3 * u * t ** 2 * p2[0] + t ** 3 * p3[0],
        u ** 3 * p0[1] + 3 * u ** 2 * t * p1[1] + 3 * u * t ** 2 * p2[1] + t ** 3 * p3[1],
    )


def bezier_path(x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist == 0:
        return [(x0, y0)]
    # Perpendicular offset gives the path a natural bow — humans don't move in straight lines
    px, py = -dy / dist, dx / dist
    bow = random.gauss(0, dist * 0.15)
    c1 = (x0 + dx * 0.33 + px * bow * 0.5, y0 + dy * 0.33 + py * bow * 0.5)
    c2 = (x0 + dx * 0.66 + px * bow, y0 + dy * 0.66 + py * bow)
    n_steps = int(gauss(dist / 8, dist / 24, 10, 120))
    return [cubic_bezier((x0, y0), c1, c2, (x1, y1), t) for t in min_jerk_profile(n_steps)]


class CDP:
    """Minimal CDP client — JSON-RPC over a single websocket to a page target."""

    def __init__(self, ws):
        self.ws = ws
        self._ids = itertools.count(1)
        self._pending: dict[int, asyncio.Future] = {}
        self._events: asyncio.Queue = asyncio.Queue()
        self._reader: asyncio.Task | None = None

    async def start(self):
        self._reader = asyncio.create_task(self._read_loop())

    async def stop(self):
        if self._reader:
            self._reader.cancel()
            try:
                await self._reader
            except asyncio.CancelledError:
                pass

    async def _read_loop(self):
        async for raw in self.ws:
            msg = json.loads(raw)
            if "id" in msg and msg["id"] in self._pending:
                fut = self._pending.pop(msg["id"])
                if "error" in msg:
                    fut.set_exception(RuntimeError(msg["error"]))
                else:
                    fut.set_result(msg.get("result", {}))
            elif "method" in msg:
                await self._events.put(msg)

    async def call(self, method: str, params: dict | None = None) -> dict:
        msg_id = next(self._ids)
        fut: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending[msg_id] = fut
        await self.ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
        return await fut

    async def wait_event(self, method: str, timeout: float = 15.0) -> dict:
        async def _w():
            while True:
                ev = await self._events.get()
                if ev["method"] == method:
                    return ev

        return await asyncio.wait_for(_w(), timeout=timeout)


async def connect_to_chrome(target_url: str) -> CDP:
    pages = json.loads(urllib.request.urlopen("http://localhost:9222/json").read())
    page = next((p for p in pages if p.get("type") == "page"), None)
    if page is None:
        new = json.loads(
            urllib.request.urlopen(
                f"http://localhost:9222/json/new?{urllib.parse.quote(target_url)}"
            ).read()
        )
        ws_url = new["webSocketDebuggerUrl"]
    else:
        ws_url = page["webSocketDebuggerUrl"]
    ws = await websockets.connect(ws_url, max_size=20 * 1024 * 1024)
    cdp = CDP(ws)
    await cdp.start()
    return cdp


# CDP doesn't report mouse position back, so the client tracks it
_mouse = {"x": 200.0, "y": 200.0}


async def cdp_mouse_move(cdp: CDP, x: float, y: float, persona: Persona):
    for px, py in bezier_path(_mouse["x"], _mouse["y"], x, y):
        await cdp.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": px, "y": py})
        await asyncio.sleep(gauss(persona.mouse_step_mu, persona.mouse_step_sd, 0.008, 0.040))
    # Overshoot + correction — humans rarely land exactly on a target on the first pass
    ox = x + random.gauss(0, persona.overshoot_sd)
    oy = y + random.gauss(0, persona.overshoot_sd)
    await cdp.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": ox, "y": oy})
    await asyncio.sleep(gauss(0.06, 0.02, 0.02, 0.15))
    await cdp.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
    _mouse["x"], _mouse["y"] = x, y


async def cdp_click(cdp: CDP, x: float, y: float, persona: Persona):
    jx = x + random.gauss(0, persona.click_jitter_sd)
    jy = y + random.gauss(0, persona.click_jitter_sd)
    await cdp_mouse_move(cdp, jx, jy, persona)
    await asyncio.sleep(gauss(0.07, 0.02, 0.03, 0.2))
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mousePressed", "x": jx, "y": jy, "button": "left", "clickCount": 1,
    })
    await asyncio.sleep(gauss(0.06, 0.015, 0.03, 0.15))
    await cdp.call("Input.dispatchMouseEvent", {
        "type": "mouseReleased", "x": jx, "y": jy, "button": "left", "clickCount": 1,
    })


async def cdp_scroll(cdp: CDP, persona: Persona, bursts: int = 3):
    for _ in range(bursts):
        burst_len = int(gauss(persona.scroll_burst_mu, persona.scroll_burst_sd, 1, 12))
        for _ in range(burst_len):
            dy = gauss(persona.scroll_delta_mu, persona.scroll_delta_sd, 80, 1200)
            await cdp.call("Input.dispatchMouseEvent", {
                "type": "mouseWheel",
                "x": _mouse["x"], "y": _mouse["y"],
                "deltaX": 0, "deltaY": dy,
            })
            await asyncio.sleep(gauss(persona.scroll_intra_mu, persona.scroll_intra_sd, 0.05, 0.4))
        await asyncio.sleep(gauss(persona.scroll_pause_mu, persona.scroll_pause_sd, 0.3, 8.0))


async def human_pause(persona: Persona):
    await asyncio.sleep(gauss(persona.action_pause_mu, persona.action_pause_sd, 0.4, 6.0))


async def wait_for_selector(cdp: CDP, selector: str, timeout: float = 15.0):
    deadline = asyncio.get_event_loop().time() + timeout
    expr = f"!!document.querySelector({json.dumps(selector)})"
    while asyncio.get_event_loop().time() < deadline:
        result = await cdp.call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        if result["result"]["value"]:
            return
        await asyncio.sleep(0.15)
    raise TimeoutError(f"selector not found: {selector}")


def parse_thread(data: dict) -> dict:
    return jmespath.search(
        """{
            text: post.caption.text,
            published_on: post.taken_at,
            id: post.id,
            pk: post.pk,
            code: post.code,
            username: post.user.username,
            user_pic: post.user.profile_pic_url,
            user_verified: post.user.is_verified,
            user_pk: post.user.pk,
            user_id: post.user.id,
            has_audio: post.has_audio,
            reply_count: view_replies_cta_string,
            reply_count_int: post.text_post_app_info.direct_reply_count,
            repost_count: post.text_post_app_info.repost_count,
            like_count: post.like_count,
            images: post.carousel_media[].image_versions2.candidates[1].url,
            image_count: post.carousel_media_count,
            videos: post.video_versions[].url
        }""",
        data,
    )


def parse_profile(data: dict) -> dict:
    result = jmespath.search(
        """{
            is_verified: is_verified,
            profile_pic: hd_profile_pic_versions[-1].url,
            username: username,
            full_name: full_name,
            bio: biography,
            bio_links: bio_links[].url,
            followers: follower_count
        }""",
        data,
    )
    if result and result.get("username"):
        result["url"] = f"https://www.threads.net/@{result['username']}"
    return result


def extract_thread_list(html: str) -> list[dict]:
    sel = Selector(html)
    datasets = sel.css('script[type="application/json"][data-sjs]::text').getall()
    threads = []
    for ds in datasets:
        if "thread_items" not in ds:
            continue
        data = json.loads(ds)
        for thread in nested_lookup("thread_items", data):
            threads.extend(parse_thread(t) for t in thread)
    return threads


def extract_from_html(html: str) -> dict:
    threads = extract_thread_list(html)
    sel = Selector(html)
    datasets = sel.css('script[type="application/json"][data-sjs]::text').getall()
    profile = None
    for ds in datasets:
        if "follower_count" not in ds:
            continue
        data = json.loads(ds)
        for u in nested_lookup("user", data):
            if isinstance(u, dict) and u.get("follower_count") is not None:
                profile = parse_profile(u)
                break
        if profile:
            break
    return {
        "thread": threads[0] if threads else None,
        "replies": threads[1:] if len(threads) > 1 else [],
        "profile": profile,
    }


async def _open_target(url: str) -> CDP:
    cdp = await connect_to_chrome(url)
    await cdp.call("Page.enable")
    await cdp.call("DOM.enable")
    await cdp.call("Runtime.enable")
    await cdp.call("Page.navigate", {"url": url})
    await cdp.wait_event("Page.loadEventFired", timeout=20)
    return cdp


async def _page_html(cdp: CDP) -> str:
    return (await cdp.call("Runtime.evaluate", {
        "expression": "document.documentElement.outerHTML",
        "returnByValue": True,
    }))["result"]["value"]


async def scrape(url: str) -> dict:
    persona = Persona()
    cdp = await _open_target(url)
    try:
        await wait_for_selector(cdp, "[data-pressable-container=true]", timeout=15)
        await human_pause(persona)
        await cdp_scroll(cdp, persona, bursts=2)
        await human_pause(persona)
        return extract_from_html(await _page_html(cdp))
    finally:
        await cdp.stop()
        await cdp.ws.close()


async def search(query: str, scrolls: int = 3) -> list[dict]:
    persona = Persona()
    url = f"https://www.threads.net/search?q={urllib.parse.quote(query)}&serp_type=default"
    cdp = await _open_target(url)
    try:
        try:
            await wait_for_selector(cdp, "[data-pressable-container=true]", timeout=15)
        except TimeoutError:
            await wait_for_selector(cdp, "article", timeout=15)
        await human_pause(persona)
        for _ in range(scrolls):
            await cdp_scroll(cdp, persona, bursts=1)
        await human_pause(persona)
        html = await _page_html(cdp)
    finally:
        await cdp.stop()
        await cdp.ws.close()
    seen, out = set(), []
    for t in extract_thread_list(html):
        pid = t.get("id") or t.get("pk")
        if pid in seen:
            continue
        seen.add(pid)
        out.append(t)
    return out


async def main():
    if len(sys.argv) < 2:
        print("usage: python threads_cdp.py <thread_url>", file=sys.stderr)
        sys.exit(1)
    result = await scrape(sys.argv[1])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
