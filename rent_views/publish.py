"""Export only the public feature, without any internal site data or routes."""
import argparse
from html import escape
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent.parent / "src/apartments/site/static/free-rent"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--url", help="Absolute public story URL for social previews")
parser.add_argument("--deals", default="/deals", help="Public deals page")
parser.add_argument("--out", default="free-rent.zip")
args = parser.parse_args()
for url in (args.url, args.deals):
    if url and url != "/deals" and (urlsplit(url).scheme != "https" or not urlsplit(url).netloc):
        parser.error("Use an absolute HTTPS URL")
page = (root / "index.html").read_text()
if args.url:
    story = escape(args.url, quote=True)
    art = escape(urljoin(args.url, "street.webp"), quote=True)
    page = page.replace('content="street.webp"', f'content="{art}"')
    page = page.replace("</head>", f'<link rel="canonical" href="{story}">\n<meta property="og:url" content="{story}">\n</head>')
if args.deals:
    dest = escape(args.deals, quote=True)
    page = page.replace('/deals?utm_source', dest + ('&amp;' if '?' in dest else '?') + 'utm_source')
with ZipFile(args.out, 'w', ZIP_DEFLATED) as z:
    z.writestr("index.html", page)
    for name in ("story.js", "three.js", "story.css", "street.webp", "LICENSE.txt",
                 "anton.woff2", "dm-sans.woff2", "bold.woff2", "ibm-plex-mono.woff2"):
        z.write(root / name, name)
