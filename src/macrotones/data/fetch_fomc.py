# src/macrotones/data/fetch_fomc.py
import io, re, time
from pathlib import Path
import requests
from bs4 import BeautifulSoup
from pdfminer.high_level import extract_text as pdf_extract_text

OUT = Path("data/raw/fomc")
OUT.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; MacroTone/1.0)"}
INDEX_URLS = [
    "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    "https://www.federalreserve.gov/monetarypolicy/fomc_historical.htm",
]

def _norm_date(s: str) -> str | None:
    m = re.search(r"(19|20)\d{2}[-_/\.](\d{1,2})(?:[-_/\.](\d{1,2}))?", s)
    if m:
        y = int(m.group(0)[:4]); mo = int(m.group(2)); d = int(m.group(3) or 1)
        return f"{y:04d}-{mo:02d}-{d:02d}"
    m = re.search(r"(19|20)\d{2}", s)
    if m:
        return f"{int(m.group(0)):04d}-01-01"
    return None

def _get(url: str) -> requests.Response:
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r

def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for sel in ["header","footer","nav",".nav",".header",".footer","script","style"]:
        for t in soup.select(sel):
            t.decompose()
    return soup.get_text("\n", strip=True)

def _extract_minute_links(index_html: str) -> list[tuple[str,str]]:
    soup = BeautifulSoup(index_html, "lxml")
    links = []
    for a in soup.find_all("a", href=True):
        label = a.get_text(" ", strip=True)
        href = a["href"]
        if not href.startswith("http"):
            href = requests.compat.urljoin("https://www.federalreserve.gov/", href)
        s = (label + " " + href).lower()
        if ("minute" in s or "minutes" in s) and ("fomc" in s or "monetarypolicy" in s):
            links.append((label, href))
    # de-dupe
    seen, uniq = set(), []
    for lab, h in links:
        if h not in seen:
            uniq.append((lab, h)); seen.add(h)
    return uniq

def main():
    print("Scanning FOMC index pages...")
    found: list[tuple[str,str]] = []
    for url in INDEX_URLS:
        try:
            resp = _get(url)
            found += _extract_minute_links(resp.text)
        except Exception as e:
            print(f"warn: failed {url}: {e}")

    if not found:
        print("No links found. You can also drop .txt files under data/raw/fomc/")
        return

    print(f"Found ~{len(found)} candidate links. Downloading...")
    saved = 0
    for label, href in found:
        try:
            date_guess = _norm_date(label) or _norm_date(href) or "1900-01-01"
            out = OUT / f"{date_guess}_minutes.txt"
            if out.exists() and out.stat().st_size > 500:
                continue

            r = _get(href)
            ctype = r.headers.get("Content-Type","").lower()
            if "pdf" in ctype or href.lower().endswith(".pdf"):
                text = pdf_extract_text(io.BytesIO(r.content))
            else:
                text = _html_to_text(r.text)

            text = (text or "").strip()
            if len(text) < 500:
                continue

            out.write_text(text, encoding="utf-8")
            saved += 1
            time.sleep(0.4)  # be polite
        except Exception as e:
            print(f"skip: {href} ({e})")
    print(f"Saved/kept {saved} files in {OUT}")

if __name__ == "__main__":
    main()
