"""
Threads scraper PoC — Playwright + Gaussian-humanized interactions.

Install:
    pip install playwright jmespath parsel nested_lookup
    playwright install chromium

Run:
    python threads_playwright.py https://www.threads.net/@zuck/post/<id>
"""

import asyncio
import json
import math
import random
import sys
import urllib.parse
from dataclasses import dataclass

import jmespath
from nested_lookup import nested_lookup
from parsel import Selector
from playwright.async_api import Page, async_playwright


@dataclass
class Persona:
    action_pause_mu: float = 1.8
    action_pause_sd: float = 0.6
    read_per_word_mu: float = 0.25
    read_per_word_sd: float = 0.08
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


async def human_pause(persona: Persona) -> None:
    await asyncio.sleep(gauss(persona.action_pause_mu, persona.action_pause_sd, 0.4, 6.0))


async def human_mouse_move(page: Page, persona: Persona, x: float, y: float) -> None:
    cur_x, cur_y = await page.evaluate("() => [window.__mx ?? 100, window.__my ?? 100]")
    for px, py in bezier_path(cur_x, cur_y, x, y):
        await page.mouse.move(px, py)
        await asyncio.sleep(gauss(persona.mouse_step_mu, persona.mouse_step_sd, 0.008, 0.040))
    # Overshoot + correction — humans rarely land exactly on a target on the first pass
    await page.mouse.move(x + random.gauss(0, persona.overshoot_sd), y + random.gauss(0, persona.overshoot_sd))
    await asyncio.sleep(gauss(0.06, 0.02, 0.02, 0.15))
    await page.mouse.move(x, y)
    await page.evaluate(f"window.__mx = {x}; window.__my = {y};")


async def human_click(page: Page, persona: Persona, x: float, y: float) -> None:
    jx = x + random.gauss(0, persona.click_jitter_sd)
    jy = y + random.gauss(0, persona.click_jitter_sd)
    await human_mouse_move(page, persona, jx, jy)
    await asyncio.sleep(gauss(0.07, 0.02, 0.03, 0.2))
    await page.mouse.down()
    await asyncio.sleep(gauss(0.06, 0.015, 0.03, 0.15))
    await page.mouse.up()


async def human_scroll(page: Page, persona: Persona, bursts: int = 3) -> None:
    for _ in range(bursts):
        burst_len = int(gauss(persona.scroll_burst_mu, persona.scroll_burst_sd, 1, 12))
        for _ in range(burst_len):
            dy = gauss(persona.scroll_delta_mu, persona.scroll_delta_sd, 80, 1200)
            await page.mouse.wheel(0, dy)
            await asyncio.sleep(gauss(persona.scroll_intra_mu, persona.scroll_intra_sd, 0.05, 0.4))
        await asyncio.sleep(gauss(persona.scroll_pause_mu, persona.scroll_pause_sd, 0.3, 8.0))


async def human_read(persona: Persona, word_count: int) -> None:
    secs = max(0.4, word_count * gauss(persona.read_per_word_mu, persona.read_per_word_sd, 0.08, 0.6))
    await asyncio.sleep(secs)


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


PROFILE_DIR = "./profiles/threads"


async def _open_context(pw):
    ctx = await pw.chromium.launch_persistent_context(
        user_data_dir=PROFILE_DIR,
        headless=False,
        viewport={"width": 1280, "height": 900},
    )
    page = ctx.pages[0] if ctx.pages else await ctx.new_page()
    return ctx, page


async def scrape(url: str) -> dict:
    persona = Persona()
    async with async_playwright() as pw:
        ctx, page = await _open_context(pw)
        try:
            await page.goto(url, wait_until="domcontentloaded")
            await page.wait_for_selector("[data-pressable-container=true]", timeout=15000)
            await human_pause(persona)
            await human_scroll(page, persona, bursts=2)
            await human_pause(persona)
            html = await page.content()
        finally:
            await ctx.close()
    return extract_from_html(html)


async def search(query: str, scrolls: int = 3) -> list[dict]:
    persona = Persona()
    url = f"https://www.threads.net/search?q={urllib.parse.quote(query)}&serp_type=default"
    async with async_playwright() as pw:
        ctx, page = await _open_context(pw)
        try:
            await page.goto(url, wait_until="domcontentloaded")
            try:
                await page.wait_for_selector("[data-pressable-container=true]", timeout=15000)
            except Exception:
                # Search SERP container may differ; fall back to any article
                await page.wait_for_selector("article", timeout=15000)
            await human_pause(persona)
            for _ in range(scrolls):
                await human_scroll(page, persona, bursts=1)
            await human_pause(persona)
            html = await page.content()
        finally:
            await ctx.close()
    # Deduplicate by post id since infinite scroll re-emits earlier items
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
        print("usage: python threads_playwright.py <thread_url>", file=sys.stderr)
        sys.exit(1)
    result = await scrape(sys.argv[1])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
