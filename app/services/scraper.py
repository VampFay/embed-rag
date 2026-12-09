import re
from typing import Any

import httpx
import tiktoken
from bs4 import BeautifulSoup

from app.logger import logger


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
        # Word-based fallback (~4 chars/token approximation)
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


async def fetch_and_clean_url(url: str, timeout_seconds: float = 12.0) -> dict[str, Any]:
    """
    Fetches an external web page, removes boilerplate elements (scripts, styles, nav, footer),
    and returns the page title, cleaned text, and metadata.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36 (EmbedRAG-Bot/1.0)",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    }

    async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True) as client:
        response = await client.get(url, headers=headers)
        response.raise_for_status()
        html = response.text

    soup = BeautifulSoup(html, "html.parser")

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
        title = url.rstrip("/").split("/")[-1].replace("-", " ").title() or "Documentation"

    # Extract text from main content if available, otherwise body
    main_container = soup.find("main") or soup.find("article") or soup.find("body") or soup
    raw_text = main_container.get_text(separator=" ", strip=True)
    clean_text = re.sub(r"\s+", " ", raw_text).strip()

    return {
        "url": url,
        "title": title,
        "text": clean_text
    }


async def process_url_into_chunks(
    url: str,
    max_tokens: int = 500,
    overlap_tokens: int = 50
) -> list[dict[str, Any]]:
    """Crawls a single URL and returns structured document chunks with metadata."""
    try:
        page_data = await fetch_and_clean_url(url)
        raw_chunks = chunk_text_by_tokens(
            text=page_data["text"],
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens
        )

        structured_chunks = []
        for idx, chunk_str in enumerate(raw_chunks):
            structured_chunks.append({
                "url": url,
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

