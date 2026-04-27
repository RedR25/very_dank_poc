"""
Threads scraper CLI — pick method (Playwright or CDP), enter a search query,
get back the high-engagement posts as JSON on stdout.

Filter: keep posts where likes > 1000 OR reposts > 100 OR replies > 100.

Usage:
    python client.py --login                            # one-time: sign in to threads.net
    python client.py                                    # interactive prompts
    python client.py --method playwright --query "ai"   # non-interactive
    python client.py --method cdp --query "ai" --scrolls 4

Options:
    --likes / --reposts / --replies   override threshold (set to 0 to disable that arm)
    --raw                             skip filtering, dump everything
"""

import argparse
import asyncio
import json
import sys
import urllib.error
import urllib.request

import threads_cdp
import threads_playwright

PROFILE_DIR = threads_playwright.PROFILE_DIR
CHROME_LAUNCH_HINT = (
    f'  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" '
    f"--remote-debugging-port=9222 --user-data-dir={PROFILE_DIR}"
)


def keep(post: dict, likes: int, reposts: int, replies: int) -> bool:
    return (
        (post.get("like_count") or 0) > likes
        or (post.get("repost_count") or 0) > reposts
        or (post.get("reply_count_int") or 0) > replies
    )


def prompt(label: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    val = input(f"{label}{suffix}: ").strip()
    return val or (default or "")


def cdp_reachable() -> bool:
    try:
        urllib.request.urlopen("http://localhost:9222/json/version", timeout=1).read()
        return True
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return False


async def login_flow() -> None:
    # Open a persistent Playwright context and wait until the user closes it.
    from playwright.async_api import async_playwright

    print(f"Opening Chromium at {PROFILE_DIR} — sign in to threads.net, then close the window.")
    async with async_playwright() as pw:
        ctx = await pw.chromium.launch_persistent_context(
            user_data_dir=PROFILE_DIR,
            headless=False,
            viewport={"width": 1280, "height": 900},
        )
        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
        await page.goto("https://www.threads.net/login")
        closed = asyncio.Event()
        ctx.on("close", lambda: closed.set())
        await closed.wait()


async def run_search(method: str, query: str, scrolls: int) -> list[dict]:
    if method == "playwright":
        return await threads_playwright.search(query, scrolls=scrolls)
    if method == "cdp":
        if not cdp_reachable():
            print(
                "Chrome is not reachable at localhost:9222. Launch it in another terminal:\n"
                + CHROME_LAUNCH_HINT,
                file=sys.stderr,
            )
            sys.exit(2)
        return await threads_cdp.search(query, scrolls=scrolls)
    raise ValueError(f"unknown method: {method}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Threads search + filter CLI")
    p.add_argument("--method", choices=["playwright", "cdp"])
    p.add_argument("--query")
    p.add_argument("--scrolls", type=int, default=3)
    p.add_argument("--likes", type=int, default=1000)
    p.add_argument("--reposts", type=int, default=100)
    p.add_argument("--replies", type=int, default=100)
    p.add_argument("--raw", action="store_true", help="skip engagement filter")
    p.add_argument("--login", action="store_true", help="open Chromium so you can sign in once")
    return p.parse_args()


async def amain() -> None:
    args = parse_args()

    if args.login:
        await login_flow()
        return

    method = args.method or prompt("Method (playwright/cdp)", "cdp")
    if method not in ("playwright", "cdp"):
        print(f"invalid method: {method}", file=sys.stderr)
        sys.exit(1)

    query = args.query or prompt("Search query")
    if not query:
        print("query is required", file=sys.stderr)
        sys.exit(1)

    posts = await run_search(method, query, args.scrolls)
    if not args.raw:
        posts = [p for p in posts if keep(p, args.likes, args.reposts, args.replies)]
    print(json.dumps(posts, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(amain())
