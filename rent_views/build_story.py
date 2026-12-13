"""Export the website and a self-contained file for offline reading."""

from pathlib import Path
from base64 import b64encode
from zipfile import ZipFile, ZIP_DEFLATED

here = Path(__file__).resolve().parent
root = here.parent / "src/apartments/site/static/why-rent"


def data(path, mime):
    return f"data:{mime};base64," + b64encode(path.read_bytes()).decode()


with ZipFile(here / "why-rent.zip", "w", ZIP_DEFLATED) as z:
    for file in sorted(root.iterdir()):
        if file.is_file():
            z.write(file, file.name)
page = (root / "index.html").read_text()
style = (root / "story.css").read_text()
for font in root.glob("*.woff2"):
    style = style.replace(f"url({font.name})", f"url({data(font, 'font/woff2')})")
page = page.replace(
    '<link rel="stylesheet" href="story.css">', f"<style>{style}</style>"
)
for name in ["three.js", "data.js", "story.js"]:
    page = page.replace(
        f'<script src="{name}"></script>',
        f"<script>{(root / name).read_text()}</script>",
    )
page = page.replace(
    'src="room.webp"', f'src="{data(root / "room.webp", "image/webp")}"'
)
page = page.replace(
    'href="LICENSE.txt"', f'href="{data(root / "LICENSE.txt", "text/plain")}"'
)
(here / "why-rent.html").write_text(page)
