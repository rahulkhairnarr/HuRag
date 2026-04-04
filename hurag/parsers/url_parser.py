"""URL parser — httpx + BeautifulSoup4 primary, Playwright fallback for JS pages."""

from __future__ import annotations

import re
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from hurag.parsers.base import PageBlock, ParsedDocument

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; HuRag/1.0; +https://github.com/rahulkhairnarr/hurag)"
    )
}
_MIN_TEXT_LEN = 200  # below this, assume JS-rendered page and fall back to Playwright


class URLParser:
    async def parse(self, source: str) -> ParsedDocument:
        """Fetch and parse a URL. Falls back to Playwright for JS-heavy pages."""
        html, final_url = await self._fetch(source)
        text, metadata = self._extract(html, final_url)

        if len(text) < _MIN_TEXT_LEN:
            try:
                html = await self._fetch_playwright(source)
                text, metadata = self._extract(html, final_url)
            except Exception as e:
                # Playwright not installed or failed — log and use what we have
                import logging
                logging.getLogger(__name__).debug(
                    "Playwright fallback failed for %s: %s", source, str(e)
                )

        # Warn if extraction yielded very little content
        if len(text) < 50:
            import logging
            logging.getLogger(__name__).warning(
                "URL extraction yielded minimal content (%d chars) for %s",
                len(text), source
            )

        blocks = [PageBlock(text=text)]
        return ParsedDocument(
            raw_text=text,
            blocks=blocks,
            metadata=metadata,
            source_type="url",
        )

    async def _fetch(self, url: str):
        async with httpx.AsyncClient(
            headers=_HEADERS, follow_redirects=True, timeout=30
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.text, str(resp.url)

    async def _fetch_playwright(self, url: str) -> str:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.goto(url, wait_until="networkidle", timeout=30_000)
            html = await page.content()
            await browser.close()
            return html

    def _extract(self, html: str, url: str):
        soup = BeautifulSoup(html, "html.parser")

        # Remove noise elements
        for tag in soup(["script", "style", "nav", "footer", "header", "aside",
                         "form", "button", "svg", "noscript", "iframe"]):
            tag.decompose()

        title = soup.title.get_text(strip=True) if soup.title else ""
        description = ""
        meta_desc = soup.find("meta", attrs={"name": "description"})
        if meta_desc:
            description = meta_desc.get("content", "")

        # Prefer <article> or <main> content
        content_el = soup.find("article") or soup.find("main") or soup.body or soup
        text = content_el.get_text(separator="\n", strip=True) if content_el else ""
        # Collapse excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)

        domain = urlparse(url).netloc
        metadata = {
            "title": title or domain,
            "description": description,
            "url": url,
            "domain": domain,
        }
        return text, metadata
