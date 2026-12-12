"""Read the two JavaScript rental searches with a bounded Oxylabs request budget."""

import time
from dataclasses import dataclass

import httpx

from streeteasy_archive.oxylabs import (
    API_URL,
    MAX_BODY,
    RetryableOxylabsError,
    _credentials,
    _result_item,
)

COMPASS = "https://www.compass.com"
CORCORAN = "https://www.corcoran.com"
SEARCHES = {
    "corcoran": CORCORAN + "/search/for-rent?regionId=1",
    "compass": COMPASS + "/for-rent/new-york-ny/",
    # Citywide search stops at nine pages even when many more units are advertised.
    **{
        f"compass-{area}": f"{COMPASS}/for-rent/{area}/"
        for area in (
            "chelsea-manhattan-ny",
            "west-village-manhattan-ny",
            "greenwich-village-manhattan-ny",
            "east-village-manhattan-ny",
            "park-slope-brooklyn-ny",
        )
    },
}


def search_url(source: str, page: int) -> str:
    """Build only known search URLs, never follow a URL supplied by a listing."""
    base = SEARCHES[source]
    if page == 1:
        return base
    return base + (f"&page={page}" if source == "corcoran" else f"p-{page}/")


@dataclass
class RenderBudget:
    limit: int
    attempts: int = 0

    def fetch(self, client: httpx.Client, source: str, page: int) -> bytes:
        """Count every submission, including one retry for transient failures."""
        payload = {
            "source": "universal",
            "url": search_url(source, page),
            "render": "html",
        }
        auth = _credentials()
        for attempt in range(2):
            if self.attempts >= self.limit:
                raise RuntimeError("Oxylabs request budget exhausted")
            self.attempts += 1
            try:
                response = client.post(
                    API_URL,
                    json=payload,
                    auth=auth,
                    timeout=180,
                    follow_redirects=False,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    raise RetryableOxylabsError(f"Oxylabs HTTP {response.status_code}")
                response.raise_for_status()
                _, _, status, html = _result_item(response.json())
                if status != 200:
                    raise RetryableOxylabsError(f"{source} HTTP {status}")
            except (httpx.TransportError, RetryableOxylabsError, ValueError):
                if attempt or self.attempts >= self.limit:
                    raise
                time.sleep(10)
                continue
            body = html.encode() if isinstance(html, str) else html
            if len(body) > MAX_BODY:
                raise ValueError("Oversized broker search response")
            return body
        raise RuntimeError("No Oxylabs response")
