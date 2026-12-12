# Writes COVERAGE.md: every backup question and its slide. Run after add_backups.py.
import re, html, pathlib
H = pathlib.Path(__file__).resolve().parent
S = re.findall(r"<section.*?</section>", (H.parent.parent / "index.html").read_text(), re.S)
T = {}
for i, x in enumerate(S, 1):
    m = re.search(r"<h[12][^>]*>(.*?)</h[12]>", x, re.S)
    if m: T[i] = html.unescape(re.sub(r"\s+", " ", re.sub("<[^>]+>", " ", m.group(1)))).strip()
def n(start): 
    r = [i for i, t in T.items() if t.startswith(start)]
    assert len(r) == 1, (start, r); return r[0]
D = [i for i, x in enumerate(S, 1) if "s-sec" in x[:120]][1:]   # section dividers, after the contents slide
b = [(T[i].split(" · ", 1)[1], i + 1) for i in D]
o = ["# Which slide answers which question", "", "Made by `src/backups/make_coverage.py`.", ""]
for k, (s, a) in enumerate(b):
    z = b[k + 1][1] - 1 if k + 1 < len(b) else len(S) + 1
    o += [f"## {s} (slides {a}–{z - 1})", "", "| Slide | Question |", "|---|---|"] + [f"| {i} | {T[i]} |" for i in range(a, z) if i in T] + [""]
o += ["## Answered inside another slide", "", "| Question | Slide |", "|---|---|"]
for q, t in [("What did PCA cost?", "What else did we try in coarse"), ("Is the search exhaustive?", "So fast over 79"), ("Is threaded RANSAC still the same?", "Do the speed-ups change"),
             ("How much does each rescue add?", "Which answer rules earn"), ("Are the board's no-matches time-outs?", "Does the time hold"), ("Has it run above 1 km on the board?", "Does the time hold"),
             ("Do training and test ground overlap?", "Are the Thermal-UAV, HyTES and NAIP"), ("What if there is no terrain map?", "What if the ground is hilly")]:
    o.append(f"| {q} | {n(t)} |")
o.append("")
(H / "COVERAGE.md").write_text("\n".join(o)); print(len(T), "slides listed")
