"""Make a shareable offline proof from the site's static files."""
from pathlib import Path
from base64 import b64encode

here = Path(__file__).resolve().parent
root = here.parent / "src/apartments/site/static/free-rent"

def data(path, mime):
    return f"data:{mime};base64," + b64encode(path.read_bytes()).decode()

page = (root / "index.html").read_text()
style = (root / "story.css").read_text()
for font in root.glob("*.woff2"):
    style = style.replace(f"url({font.name})", f"url({data(font,'font/woff2')})")
page = page.replace('<link rel="stylesheet" href="story.css">', f"<style>{style}</style>")
for name in ["three.js", "story.js"]:
    page = page.replace(f'<script src="{name}"></script>', f'<script>{(root / name).read_text()}</script>')
page = page.replace('src="street.webp"', f'src="{data(root / "street.webp","image/webp")}"')
page = page.replace('href="LICENSE.txt"', f'href="{data(root / "LICENSE.txt","text/plain")}"')
(here / "index.html").write_text(page)
