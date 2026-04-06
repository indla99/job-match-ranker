import re
import time
import logging
from urllib.parse import urlparse, urlencode, parse_qs

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# User-Agent rotation pool
# ---------------------------------------------------------------------------
_USER_AGENTS = [
    # Chrome on Mac
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    # Chrome on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    # Firefox on Mac
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:125.0) "
    "Gecko/20100101 Firefox/125.0",
    # Safari on Mac
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    # Mobile Chrome (useful for sites that serve lighter mobile pages)
    "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36",
    # Googlebot (some sites whitelist bots)
    "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
]

_BASE_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}

_FAIL_MSG = (
    "Could not extract the job posting from this URL. "
    "The site may require login, block automated access, or the listing "
    "may have expired.\n\n"
    "Suggestion: open the page in your browser, copy the full job "
    "description text, and paste it directly instead of providing the URL."
)


# ---------------------------------------------------------------------------
# HTML -> plain-text helper
# ---------------------------------------------------------------------------
def _html_to_text(html: str) -> str:
    """Strip tags and boilerplate from raw HTML, return readable text."""
    # Remove non-content blocks
    html = re.sub(r'<script[^>]*>.*?</script>', ' ', html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<style[^>]*>.*?</style>', ' ', html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<nav[^>]*>.*?</nav>', ' ', html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<footer[^>]*>.*?</footer>', ' ', html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r'<header[^>]*>.*?</header>', ' ', html, flags=re.DOTALL | re.IGNORECASE)

    # Structural tags -> newlines
    html = re.sub(r'<br\s*/?>', '\n', html, flags=re.IGNORECASE)
    html = re.sub(r'</(p|div|li|h[1-6]|tr)>', '\n', html, flags=re.IGNORECASE)
    html = re.sub(r'<[^>]+>', ' ', html)

    # Common HTML entities
    html = re.sub(r'&nbsp;', ' ', html)
    html = re.sub(r'&amp;', '&', html)
    html = re.sub(r'&lt;', '<', html)
    html = re.sub(r'&gt;', '>', html)
    html = re.sub(r'&#\d+;', ' ', html)
    html = re.sub(r'&\w+;', ' ', html)

    lines = []
    for line in html.split('\n'):
        line = re.sub(r'\s+', ' ', line).strip()
        if line and len(line) > 2:
            lines.append(line)

    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Generic fetch with retries + UA rotation
# ---------------------------------------------------------------------------
def _fetch_with_retries(
    url: str,
    *,
    max_retries: int = 3,
    extra_headers: dict | None = None,
) -> httpx.Response:
    """Try fetching *url* with rotating User-Agents.  Returns the first
    successful (2xx) response or raises after all retries are exhausted."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        headers = {**_BASE_HEADERS, "User-Agent": _USER_AGENTS[attempt % len(_USER_AGENTS)]}
        if extra_headers:
            headers.update(extra_headers)
        try:
            with httpx.Client(
                headers=headers,
                follow_redirects=True,
                verify=False,
                timeout=25,
            ) as client:
                resp = client.get(url)
                if resp.status_code < 400:
                    return resp
                last_exc = httpx.HTTPStatusError(
                    f"HTTP {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
                logger.debug("Attempt %d for %s -> %s", attempt + 1, url, resp.status_code)
        except httpx.HTTPError as exc:
            last_exc = exc
            logger.debug("Attempt %d for %s failed: %s", attempt + 1, url, exc)
        # Brief back-off between retries
        if attempt < max_retries - 1:
            time.sleep(1.5 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Site-specific scrapers
# ---------------------------------------------------------------------------

def _scrape_linkedin(url: str) -> str:
    """Handle LinkedIn job URLs.

    LinkedIn aggressively blocks scrapers.  We try, in order:
    1. The public guest API endpoint (returns HTML fragments).
    2. The mobile-friendly page variant.
    3. The original URL with a bot-style UA.
    """
    parsed = urlparse(url)

    # Extract the numeric job ID from various LinkedIn URL formats
    job_id: str | None = None
    # /jobs/view/<id>
    match = re.search(r'/jobs/view/(\d+)', url)
    if match:
        job_id = match.group(1)
    # currentJobId query param
    if not job_id:
        qs = parse_qs(parsed.query)
        job_id = qs.get("currentJobId", [None])[0]

    attempts: list[str] = []

    # Strategy 1: guest API (returns partial HTML with the description)
    if job_id:
        guest_api = (
            f"https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/"
            f"?currentJobId={job_id}"
        )
        attempts.append(guest_api)

    # Strategy 2: mobile page variant
    mobile_url = url.replace("www.linkedin.com", "www.linkedin.com")
    if job_id:
        mobile_url = f"https://www.linkedin.com/jobs/view/{job_id}/"
    attempts.append(mobile_url)

    # Strategy 3: original URL
    if url not in attempts:
        attempts.append(url)

    for attempt_url in attempts:
        try:
            resp = _fetch_with_retries(
                attempt_url,
                extra_headers={
                    "Referer": "https://www.google.com/",
                    "sec-fetch-dest": "document",
                    "sec-fetch-mode": "navigate",
                    "sec-fetch-site": "cross-site",
                },
            )
            text = _html_to_text(resp.text)
            if len(text) >= 50:
                return text
        except Exception:
            logger.debug("LinkedIn attempt failed for %s", attempt_url)
            continue

    raise ValueError(_FAIL_MSG)


def _scrape_greenhouse(url: str) -> str:
    """Handle Greenhouse job board URLs.

    Supports both ``boards.greenhouse.io`` and ``job-boards.greenhouse.io``.
    Greenhouse also exposes a JSON API we can try first.
    """
    parsed = urlparse(url)

    # Normalise host: job-boards.greenhouse.io -> boards.greenhouse.io
    normalised_url = url
    if "job-boards.greenhouse.io" in parsed.netloc:
        normalised_url = url.replace("job-boards.greenhouse.io", "boards.greenhouse.io")

    # Try the JSON API:  boards.greenhouse.io/embed/job_app?token=<TOKEN>
    # or boards.greenhouse.io/<company>/jobs/<id>
    token_match = re.search(r'token=([^&]+)', url) or re.search(r'/jobs/(\d+)', url)
    if token_match:
        token = token_match.group(1)
        json_url = f"https://boards-api.greenhouse.io/v1/boards//jobs/{token}"
        try:
            resp = _fetch_with_retries(json_url, extra_headers={"Accept": "application/json"})
            data = resp.json()
            parts: list[str] = []
            if data.get("title"):
                parts.append(data["title"])
            if data.get("location", {}).get("name"):
                parts.append(f"Location: {data['location']['name']}")
            content = data.get("content", "")
            if content:
                parts.append(_html_to_text(content))
            text = "\n".join(parts)
            if len(text) >= 50:
                return text
        except Exception:
            logger.debug("Greenhouse JSON API failed for %s", url)

    # Fallback: scrape the HTML page directly
    resp = _fetch_with_retries(normalised_url)
    text = _html_to_text(resp.text)
    if len(text) >= 50:
        return text

    # Try original URL if we normalised it
    if normalised_url != url:
        resp = _fetch_with_retries(url)
        text = _html_to_text(resp.text)
        if len(text) >= 50:
            return text

    raise ValueError(_FAIL_MSG)


def _scrape_lever(url: str) -> str:
    """Handle Lever (jobs.lever.co) URLs."""
    # Lever pages are generally scraper-friendly.  Just fetch directly.
    resp = _fetch_with_retries(url)
    text = _html_to_text(resp.text)
    if len(text) >= 50:
        return text
    raise ValueError(_FAIL_MSG)


def _scrape_indeed(url: str) -> str:
    """Handle Indeed /viewjob URLs.

    Indeed blocks aggressively; we try the mobile endpoint and a
    ``viewjob`` variant with minimal params.
    """
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    jk = qs.get("jk", [None])[0]

    attempts = [url]
    if jk:
        # Mobile / minimal variant
        attempts.insert(0, f"https://m.indeed.com/viewjob?jk={jk}")

    for attempt_url in attempts:
        try:
            resp = _fetch_with_retries(
                attempt_url,
                extra_headers={"Referer": "https://www.google.com/"},
            )
            text = _html_to_text(resp.text)
            if len(text) >= 50:
                return text
        except Exception:
            logger.debug("Indeed attempt failed for %s", attempt_url)
            continue

    raise ValueError(_FAIL_MSG)


def _scrape_generic(url: str) -> str:
    """Generic fallback that works for most career pages."""
    resp = _fetch_with_retries(url)
    text = _html_to_text(resp.text)
    if len(text) >= 50:
        return text
    raise ValueError(_FAIL_MSG)


# ---------------------------------------------------------------------------
# Router - pick the right scraper based on the URL
# ---------------------------------------------------------------------------
_SITE_SCRAPERS = [
    (lambda u: "linkedin.com" in u, _scrape_linkedin),
    (lambda u: "greenhouse.io" in u, _scrape_greenhouse),
    (lambda u: "jobs.lever.co" in u, _scrape_lever),
    (lambda u: "indeed.com/viewjob" in u or "indeed.com/m/viewjob" in u, _scrape_indeed),
]


def scrape_job_posting(url: str) -> str:
    """Scrape a job posting URL and return the plain-text content.

    Supports site-specific strategies for LinkedIn, Greenhouse, Lever,
    and Indeed, with a generic fallback for all other sites.  Retries
    with rotating User-Agent headers on failure.

    Returns the extracted text (capped at 15 000 chars).
    Raises ``ValueError`` with a user-friendly message on failure.
    """
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    try:
        for predicate, scraper in _SITE_SCRAPERS:
            if predicate(url):
                text = scraper(url)
                if len(text) > 15000:
                    text = text[:15000]
                return text

        # No site-specific scraper matched -> generic
        text = _scrape_generic(url)
        if len(text) > 15000:
            text = text[:15000]
        return text

    except ValueError:
        # Already a user-friendly message; re-raise as-is.
        raise
    except Exception as exc:
        logger.error("Scraping failed for %s: %s", url, exc)
        raise ValueError(_FAIL_MSG) from exc
