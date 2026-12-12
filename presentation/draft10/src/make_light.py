#!/usr/bin/env python3
"""Build a light-theme copy of the draft10 deck for a bright / glared projector.

Reads index.html, the stylesheets and the scripts it loads, rewrites every colour literal
(#hex, rgb(), rgba()) and writes:
    light.html          (same slides, light theme)
    L_<name>.css        (light copies of the stylesheets)
    js/L_<name>.js      (light copies of the scripts; canvas colours live there)
    light.css           (a few hand overrides, loaded last)
The original deck (index.html, *.css, js/*.js) is not changed. Run again after build10.py.

Colour rule:
  * near-neutral colours: lightness is inverted (dark page -> near white, light text -> near black);
    greys come out darker than a plain inversion so they survive projector glare.
  * dark tinted colours (panel backgrounds): become light tints.
  * bright accents (lime, pink, gold): kept in hue, made dark and saturated (L about 0.24-0.32),
    so they keep about 5:1 or better contrast against white.
"""
import colorsys, re, sys
from pathlib import Path

D = Path(__file__).resolve().parent.parent


def tf(r, g, b):
    h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
    chroma = (max(r, g, b) - min(r, g, b)) / 255
    if chroma < 0.12:                      # neutral
        if l < 0.08:                       # page and panel backgrounds -> white / near white
            l2 = 1 - l * 0.4
        elif l < 0.25:                     # dark lines, borders, grid -> visible mid-light grey
            l2 = 0.95 - (l - 0.08) / 0.17 * 0.25
        else:                              # text and labels -> dark
            l2 = max(0.04, (1 - l) * 0.62)
        s2 = s
    elif l < 0.22:                         # dark tinted background
        l2, s2 = 1 - l * 0.5, s * 0.8
    elif l > 0.42:                         # bright accent -> deep accent
        l2, s2 = 0.24 + (l - 0.42) * 0.2, min(1.0, s * 1.15)
    else:                                  # mid tones stay
        l2, s2 = l, s
    rr, gg, bb = colorsys.hls_to_rgb(h, l2, s2)
    return round(rr * 255), round(gg * 255), round(bb * 255)


HEX = re.compile(r'(?<![\w&])#([0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})(?![\w-])')
RGB = re.compile(r'rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*(,\s*[\d.]+\s*)?\)')


def conv_hex(m, text, skip_ids):
    s = m.group(1)
    pre = text[max(0, m.start() - 6):m.start()]
    if pre.endswith('href="') or pre.endswith("href='") or s in skip_ids:
        return m.group(0)
    if len(s) in (3, 4):
        s = ''.join(c * 2 for c in s)
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    out = '#%02X%02X%02X' % tf(r, g, b)
    if len(s) == 8:
        out += s[6:8]
    return out


def conv_rgb(m):
    r, g, b = (int(m.group(i)) for i in (1, 2, 3))
    r2, g2, b2 = tf(r, g, b)
    a = m.group(4)
    return f'rgba({r2},{g2},{b2}{a})' if a else f'rgb({r2},{g2},{b2})'


def recolor(text, skip_ids):
    text = HEX.sub(lambda m: conv_hex(m, text, skip_ids), text)
    text = RGB.sub(conv_rgb, text)
    return text


def light_logo():
    # the logo has white lettering for a dark page; make a copy with dark lettering, green marks kept
    from PIL import Image
    im = Image.open(D / 'assets/ideaforge_logo.png').convert('RGBA')
    px = im.load()
    for y in range(im.height):
        for x in range(im.width):
            r, g, b, a = px[x, y]
            if a and max(r, g, b) - min(r, g, b) < 40 and min(r, g, b) > 120:
                px[x, y] = (22, 28, 25, a)
    im.save(D / 'assets/ideaforge_logo_light.png')


def main(src=None, write_html=True):
    light_logo()
    html = Path(src or D / 'index.html').read_text(encoding='utf-8')
    skip_ids = set(re.findall(r'\bid="([0-9a-fA-F]{3,8})"', html))
    # stylesheets
    for href in re.findall(r'<link rel="stylesheet" href="([^"?]+\.css)', html):
        src = D / href
        (D / ('L_' + src.name)).write_text(recolor(src.read_text(encoding='utf-8'), skip_ids), encoding='utf-8')
        html = re.sub(r'href="' + re.escape(href), 'href="L_' + src.name, html)
    # scripts
    for srcp in re.findall(r'<script src="(js/[^"?]+\.js)', html):
        src = D / srcp
        (src.parent / ('L_' + src.name)).write_text(recolor(src.read_text(encoding='utf-8'), skip_ids), encoding='utf-8')
        html = html.replace('src="' + srcp, 'src="js/L_' + src.name)
    html = recolor(html, skip_ids)
    html = html.replace('assets/ideaforge_logo.png', 'assets/ideaforge_logo_light.png')
    dj = D / 'js/L_deck.js'
    dj.write_text(dj.read_text(encoding='utf-8').replace('assets/ideaforge_logo.png', 'assets/ideaforge_logo_light.png'), encoding='utf-8')
    # every canvas text gets a box so it reads on the green map: dark text -> pale box, light text -> dark box.
    # Big figures (e.g. "≈ 180 GB" on page 04) get white text on a dark box.
    # A figure = 40 px or larger, has a digit, and is not a bare 1-2 digit step number. Accent figures get a dark
    # green box, the rest a near-black one. The box is drawn under the text, inside the same fade.
    sj = D / 'js/L_scenes.js'
    s = sj.read_text(encoding='utf-8')
    a = 'c.fillStyle = col; if (!window.PPTX_NOTEXT) c.fillText(s, x, y + dy);'
    b = ('if (!window.PPTX_NOTEXT && /\\S/.test(s)) { const bw = c.measureText(s).width, fig = z >= 40 && /\\d/.test(s) && !/^\\d{1,2}$/.test(s), '
         'p = z * (fig ? .22 : .16), bx = (ta === "center" ? x - bw / 2 : ta === "right" ? x - bw : x) - p, '
         'lt = /^#[0-9a-f]{6}/i.test(col) && parseInt(col.slice(1, 3), 16) * .299 + parseInt(col.slice(3, 5), 16) * .587 + parseInt(col.slice(5, 7), 16) * .114 > 150; '
         'c.fillStyle = fig ? (col === C.k ? "#2F5208" : "#1B231E") : lt ? "rgba(27,35,30,.88)" : "rgba(247,250,243,.9)"; '
         'c.beginPath(); c.roundRect(bx, y + dy - z * (fig ? .58 : .56), bw + 2 * p, z * (fig ? 1.16 : 1.12), z * .14); c.fill(); if (fig) col = "#FFFFFF"; } ' + a)
    assert s.count(a) == 1, a
    sj.write_text(s.replace(a, b), encoding='utf-8')
    # the 3D world (three.js) keeps its fog / background / lime as shader floats: set them to the light palette
    # (light green map: paper = assets/bg_light.jpg's lightest colour)
    wj = D / 'js/L_world.js'
    w = wj.read_text(encoding='utf-8')
    for a, b in [('Pt(.0275,.0353,.0392)', 'Pt(.965,.98,.945)'), ('vec3(.0275,.0353,.0392)', 'vec3(.965,.98,.945)'),
                 ('Pt(.549,.776,.247)', 'Pt(.28,.42,.10)'), ('vec3(.549,.776,.247)', 'vec3(.28,.42,.10)'),
                 # terrain: dimming (uLum) and the outside-the-disc shade fade toward the light background, not toward black
                 ('vec3 c=mix(uBg,vec3(.60,.67,.63),pow(g,1.5)*.85)*uLum;', 'vec3 c=mix(uBg,mix(vec3(.62,.76,.52),vec3(.975,.99,.955),pow(g,1.2)),uLum*uLum);'),
                 # no glow: on a white page the bloom pass blows the light ground out into white blotches
                 ('(960,540),.38,.5,.72)', '(960,540),0.,.5,.72)'),
                 ('c*=mix(1., r<uDisc.z?1.:.28, uDisc.w);', 'c=mix(c,uBg,(r<uDisc.z?0.:.72)*uDisc.w);'),
                 # flat map overlay: dark detail on white instead of light detail on black
                 ('vec4(pow(vec3(.86,.9,.87)*pow(g,1.15)*.85,vec3(2.2)),uO)', 'vec4(pow(mix(vec3(.965,.98,.945),vec3(.20,.32,.14),pow(g,1.15)*.85),vec3(2.2)),uO)')]:
        assert a in w, a
        w = w.replace(a, b)
    wj.write_text(w, encoding='utf-8')
    html = html.replace('</head>', '<link rel="stylesheet" href="light.css">\n</head>', 1)
    if not write_html:
        return html
    (D / 'light.html').write_text(html, encoding='utf-8')
    print('wrote light.html and', len(list(D.glob('L_*.css'))), 'css,', len(list((D / 'js').glob('L_*.js'))), 'js')


if __name__ == '__main__':
    sys.exit(main())
