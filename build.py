#!/usr/bin/env python3
"""
Assemble the single-file page.

    python3 build.py            ->  index.html

Everything the page needs is inlined: styles, fonts, scripts and the model's
weights. The result can be opened from disk, hosted on GitHub Pages, or
published anywhere that serves one HTML file.
"""
import base64, glob, json, os, re, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
OUT = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "index.html")

JS_ORDER = ["model.js", "world.js", "bpe.js", "paper.js", "classic.js", "quiz.js", "core.js", "figs-basics.js", "figs-machine.js",
            "figs-attention.js", "figs-paper.js", "figs-rest.js", "figs-classic.js", "figs-w2v.js", "figs-bert.js", "figs-quiz.js", "main.js"]

FONTS = [
    ("Atkinson Hyperlegible Next", "normal", "200 800", "atkinson-hyperlegible-next-latin-wght-normal.woff2"),
    ("Atkinson Hyperlegible Next", "italic", "200 800", "atkinson-hyperlegible-next-latin-wght-italic.woff2"),
    ("Atkinson Hyperlegible Mono", "normal", "200 800", "atkinson-hyperlegible-mono-latin-wght-normal.woff2"),
]


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def fonts_css():
    out = []
    for family, style, weight, fname in FONTS:
        path = os.path.join(SRC, "fonts", fname)
        if not os.path.exists(path):
            print("  (font missing, falling back to system fonts):", fname)
            continue
        b64 = base64.b64encode(open(path, "rb").read()).decode()
        out.append(
            f"@font-face{{font-family:'{family}';font-style:{style};font-weight:{weight};font-display:swap;"
            f"src:url(data:font/woff2;base64,{b64}) format('woff2');}}"
        )
    return "\n".join(out)


def main():
    html = read(os.path.join(SRC, "index.html"))
    sections = "\n".join(read(p) for p in sorted(glob.glob(os.path.join(SRC, "sections", "*.html"))))
    css = "\n".join(read(p) for p in sorted(glob.glob(os.path.join(SRC, "css", "*.css"))))
    js = []
    for name in JS_ORDER:
        p = os.path.join(SRC, "js", name)
        if os.path.exists(p):
            js.append(f"/* ===== {name} ===== */\n" + read(p))
    weights = read(os.path.join(SRC, "weights.json"))
    json.loads(weights)  # fail early if it is not valid JSON
    weights = weights.replace("</", "<\\/")

    html = html.replace("<!--SECTIONS-->", sections)
    html = html.replace("/*FONTS*/", fonts_css())
    html = html.replace("/*CSS*/", css)
    bert = open(os.path.join(SRC, "bert.json"), encoding="utf-8").read()
    html = html.replace("/*WEIGHTS*/", "const TL_PACK = " + weights + ";\nconst TB_PACK = " + bert + ";")
    html = html.replace("/*JS*/", "\n".join(js).replace("</script", "<\\/script"))
    left = re.findall(r"/\*(?:FONTS|CSS|WEIGHTS|JS)\*/|<!--SECTIONS-->", html)
    assert not left, left
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"built {os.path.relpath(OUT, ROOT)}: {os.path.getsize(OUT) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
