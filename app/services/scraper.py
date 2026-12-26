import asyncio
import ipaddress
import re
import socket
from functools import lru_cache
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
import tiktoken
from bs4 import BeautifulSoup

from app.logger import logger

ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_CONTENT_TYPES = {"text/html", "text/plain", "application/xhtml+xml"}
REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
MAX_REDIRECTS = 5
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MB
CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")


def _is_blocked_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Returns True if an IP address is non-public, loopback, link-local, or reserved."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_blocked_ip(ip_obj.ipv4_mapped)
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    ):
        return True
    return isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in CGNAT_NETWORK


def validate_public_url(url: str) -> str:
    """
    Validates that a URL uses http/https and resolves strictly to public IPs
    to protect against SSRF (loopback, RFC1918, link-local/metadata, IPv6-mapped).
    """
    parsed = urlsplit(url.strip())
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URLs containing embedded credentials are not allowed")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("URL is missing a valid hostname")

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)

    # Check literal IPs directly before DNS lookup
    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_blocked_ip(literal_ip):
            raise ValueError(f"Blocked unsafe IP address target: {literal_ip}")
        return parsed.geturl()

    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Unable to resolve hostname: {hostname}") from exc

    if not addr_info:
        raise ValueError(f"Hostname resolved to no addresses: {hostname}")

    for info in addr_info:
        raw_ip = info[4][0]
        ip_obj = ipaddress.ip_address(raw_ip)
        if _is_blocked_ip(ip_obj):
            raise ValueError(f"Blocked unsafe resolved IP ({raw_ip}) for host {hostname}")

    return parsed.geturl()


@lru_cache(maxsize=8)
def get_token_encoder(model_name: str = "text-embedding-3-small"):
    try:
        return tiktoken.encoding_for_model(model_name)
    except (KeyError, ValueError, OSError, RuntimeError):
        return tiktoken.get_encoding("cl100k_base")


def chunk_text_by_tokens(
    text: str,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
    model_name: str = "text-embedding-3-small"
) -> list[str]:
    """Splits a body of text into sliding token windows using tiktoken."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    try:
        encoder = get_token_encoder(model_name)
        tokens = encoder.encode(cleaned)

        if len(tokens) <= max_tokens:
            return [cleaned]

        chunks = []
        start = 0
        step = max(max_tokens - overlap_tokens, 1)

        while start < len(tokens):
            end = min(start + max_tokens, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_str = encoder.decode(chunk_tokens).strip()
            if chunk_str:
                chunks.append(chunk_str)
            if end >= len(tokens):
                break
            start += step

        return chunks
    except (KeyError, ValueError, TypeError, UnicodeDecodeError, OSError, RuntimeError) as exc:
        logger.debug(f"Tiktoken chunking unavailable, using word chunking: {exc}")
        words = cleaned.split(" ")
        word_chunk_size = int(max_tokens * 0.75)
        word_overlap = int(overlap_tokens * 0.75)
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i : i + word_chunk_size]).strip()
            if chunk:
                chunks.append(chunk)
            i += max(word_chunk_size - word_overlap, 1)
        return chunks


async def fetch_and_clean_url(
    url: str,
    timeout_seconds: float = 12.0,
    client: httpx.AsyncClient | None = None,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> dict[str, Any]:
    """
    Fetches a public web page safely (SSRF-validated on every redirect hop,
    strict Content-Type allowlist, streamed max-body byte cap), strips boilerplate,
    and returns the page title, cleaned text, and final URL.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36 (EmbedRAG-Bot/1.0)",
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1"
    }

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=False)

    try:
        current_url = url
        body_text = ""
        content_type = ""

        for _ in range(MAX_REDIRECTS + 1):
            current_url = await asyncio.to_thread(validate_public_url, current_url)
            async with active_client.stream(
                "GET",
                current_url,
                headers=headers,
                follow_redirects=False,
            ) as response:
                if response.status_code in REDIRECT_STATUS_CODES:
                    location = response.headers.get("location")
                    if not location:
                        raise ValueError(f"Redirect ({response.status_code}) missing Location header")
                    current_url = urljoin(current_url, location)
                    continue

                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if content_type not in ALLOWED_CONTENT_TYPES:
                    raise ValueError(f"Unsupported Content-Type: {content_type or 'missing'}")

                content_length = response.headers.get("content-length")
                if content_length and content_length.strip().isdigit() and int(content_length) > max_bytes:
                    raise ValueError(f"Response exceeds maximum allowed size ({max_bytes} bytes)")

                buffer = bytearray()
                async for chunk in response.aiter_bytes():
                    buffer.extend(chunk)
                    if len(buffer) > max_bytes:
                        raise ValueError(f"Response exceeds maximum allowed size ({max_bytes} bytes)")

                encoding = response.encoding or "utf-8"
                body_text = buffer.decode(encoding, errors="replace")
                break
        else:
            raise ValueError(f"Exceeded maximum redirects ({MAX_REDIRECTS}) while fetching {url}")
    finally:
        if owns_client:
            await active_client.aclose()

    if content_type == "text/plain":
        clean_text = re.sub(r"\s+", " ", body_text).strip()
        title = current_url.rstrip("/").split("/")[-1].replace("-", " ").title() or "Documentation"
        return {
            "url": current_url,
            "title": title,
            "text": clean_text
        }

    soup = BeautifulSoup(body_text, "html.parser")

    # Strip noisy elements
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg", "form", "aside"]):
        tag.decompose()

    # Extract page title
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif soup.find("h1"):
        h1 = soup.find("h1")
        if h1 and h1.text:
            title = h1.text.strip()

    if not title:
        title = current_url.rstrip("/").split("/")[-1].replace("-", " ").title() or "Documentation"

    # Extract text from main content if available, otherwise body
    main_container = soup.find("main") or soup.find("article") or soup.find("body") or soup
    raw_text = main_container.get_text(separator=" ", strip=True)
    clean_text = re.sub(r"\s+", " ", raw_text).strip()

    return {
        "url": current_url,
        "title": title,
        "text": clean_text
    }


async def process_url_into_chunks(
    url: str,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
    client: httpx.AsyncClient | None = None,
) -> list[dict[str, Any]]:
    """Crawls a single URL and returns structured document chunks with metadata."""
    try:
        page_data = await fetch_and_clean_url(url, client=client)
        raw_chunks = chunk_text_by_tokens(
            text=page_data["text"],
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens
        )

        structured_chunks = []
        for idx, chunk_str in enumerate(raw_chunks):
            structured_chunks.append({
                "url": page_data["url"],
                "title": page_data["title"],
                "content": chunk_str,
                "metadata": {
                    "source": "web_scrape",
                    "chunk_index": idx,
                    "total_chunks": len(raw_chunks),
                    "character_count": len(chunk_str)
                }
            })
        return structured_chunks
    except (httpx.HTTPError, ValueError, TypeError, UnicodeDecodeError, OSError, RuntimeError) as exc:
        logger.error(f"Failed to scrape and chunk {url}: {exc}")
        return []


def process_faqs_into_chunks(faqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Converts structured FAQ items into searchable document chunks with citations."""
    structured_chunks = []
    for faq in faqs:
        q = faq.get("question", "").strip()
        a = faq.get("answer", "").strip()
        url = faq.get("url") or "https://acmecloud.ai/faq"
        title = faq.get("title") or "Frequently Asked Questions"

        if not q or not a:
            continue

        content = f"Question: {q}\nAnswer: {a}"
        structured_chunks.append({
            "url": str(url),
            "title": str(title),
            "content": content,
            "metadata": {
                "source": "faq_catalog",
                "question": q
            }
        })
    return structured_chunks
