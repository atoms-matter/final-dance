"""Insert new backup slides into a hand-edited index.html and renumber everything after them (13 Dec).

usage: python3 insert_backups.py <deck dir> "<title of the slide to insert after>" <builder> [<builder> ...]
builder = a function name in slides_boq_megaloc.py; it gets the section label of the slide it follows.
Renumbers: href="#N" links, the numbers in section question lists and the contents ranges, and "slide N" / "backup N"
mentions in text and speaker notes. Rebuilds the question list of the section the slides join (spacing shrinks so every
row stays above y = 1030). Refuses to insert a title that is already in the deck.
"""
import re, sys, os, html
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slides_boq_megaloc as SB

D, AFTER, builders = sys.argv[1], sys.argv[2], sys.argv[3:]
P = os.path.join(D, "index.html")
src = open(P, encoding="utf-8").read()
secs = re.findall(r"<section.*?</section>", src, re.S)
title = lambda x: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m.group(1)))).strip() if (m := re.search(r"<h2[^>]*>(.*?)</h2>", x, re.S)) else ""
titles = [title(x) for x in secs]
k = [i for i, t in enumerate(titles, 1) if t.startswith(AFTER)]
assert len(k) == 1, (AFTER, k)
k = k[0]
prev = secs[k - 1]
label = re.search(r'<a href="#\d+"[^>]*>\d+ · [^<]+</a>(?=\s*</section>)', prev).group(0)
new = [getattr(SB, b)(label) for b in builders]
for x in new:
    assert title(x) not in titles, ("already in the deck", title(x))
m = len(new)
mp = lambda n: n if n <= k else n + m


def renum(x):
    x = re.sub(r'href="#(\d+)"', lambda g: f'href="#{mp(int(g.group(1)))}"', x)
    x = re.sub(r'(<b style="color:var\(--lime\);width:\d+px;flex:none">)(\d+)(</b>)', lambda g: g.group(1) + str(mp(int(g.group(2)))) + g.group(3), x)
    x = re.sub(r'(<span style="color:var\(--lime\)">)(\d+)–(\d+)(</span>)', lambda g: f"{g.group(1)}{mp(int(g.group(2)))}–{mp(int(g.group(3)))}{g.group(4)}", x)
    x = re.sub(r"\b([Ss]lides?|[Bb]ackups?)(\s+)(\d+(?:\s*(?:–|-|to|and|or|,)\s*\d+)*)",
               lambda g: g.group(1) + g.group(2) + re.sub(r"\d+", lambda h: str(mp(int(h.group(0)))), g.group(3)), x)
    return x


out = [renum(x) for x in secs]
# the divider whose question list holds the slide we insert after: add the new questions and lay the list out again
dv = [i for i, x in enumerate(out) if "s-sec" in x and f'href="#{k}"' in x and "Section divider" in x]
assert len(dv) == 1, dv
d = out[dv[0]]
rows = re.findall(r'<a href="#(\d+)"[^>]*><b [^>]*>\d+</b><span[^>]*>(.*?)</span></a>', d, re.S)   # short label kept; title= tooltip dropped on rebuild
pos = [i for i, (n, _) in enumerate(rows) if int(n) == k][0]
rows[pos + 1:pos + 1] = [(str(k + 1 + j), re.search(r"<h2[^>]*>(.*?)</h2>", x, re.S).group(1)) for j, x in enumerate(new)]
rows = [(n, re.sub(r"<[^>]+>", "", t)) for n, t in rows]
two = len(rows) > 7
per = -(-len(rows) // 2) if two else len(rows)
gap = min(66, (1000 - 270) // max(per - 1, 1))
LINK = 'onclick="event.stopPropagation()" style="color:inherit;text-decoration:none;'
html_rows = "".join(
    f'<a href="#{n}" {LINK}position:absolute;left:{110 + (j // per) * 870 if two else 110}px;top:{270 + (j % per) * gap}px;'
    f'width:{830 if two else 1700}px;display:flex;gap:22px;font-size:{23 if two else 30}px;line-height:1.25;border-top:1px solid var(--line);padding-top:12px">'
    f'<b style="color:var(--lime);width:52px;flex:none">{n}</b><span>{t}</span></a>' for j, (n, t) in enumerate(rows))
a = d.index("</h2>") + 5
d = d[:a] + html_rows + d[d.rindex("</a>") + 4:]
out[dv[0]] = d
out[k:k] = new
# rebuild: keep the text between sections as it was
pieces, p0 = [], src.index(secs[0])
seps = []
for i, x in enumerate(secs):
    s0 = src.index(x, p0); e0 = s0 + len(x)
    nx = src.index(secs[i + 1], e0) if i + 1 < len(secs) else len(src)
    seps.append(src[e0:nx]); p0 = e0
body = ""
for i in range(len(secs)):
    body += out[i if i < k else i + m] + seps[i] if i != k - 1 else out[i] + "\n\n" + "\n\n".join(new) + seps[i]
open(P, "w", encoding="utf-8").write(src[:src.index(secs[0])] + body)
print(f"{P}: {m} slide(s) after {k} ({AFTER}); slides after it moved by {m}; question list of divider {dv[0] + 1} now {len(rows)} rows, gap {gap}px")
