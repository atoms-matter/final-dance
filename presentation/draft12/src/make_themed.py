#!/usr/bin/env python3
"""One deck, two themes: rewrite index.html so a button (top right, or the T key) switches dark <-> light.

Run after build10.py, or after editing index.html by hand: the dark page is recovered from index.html itself
(unthemed()), saved to src/index_dark.html, and the themed page rebuilt, so this can be run again safely. Steps:
  * make_light.py builds the light assets (L_*.css, js/L_*.js, the light logo);
  * a script in <head> picks the theme (?theme=light|dark in the URL, else the last choice kept in
    localStorage, else dark) and writes the matching stylesheets; light also loads light.css;
  * in light, a script at the end of the page recolours the slide markup with the same colour table
    make_light.py uses (built here from the page itself), then loads the js/L_*.js scripts;
  * the slide-local inline scripts are held back (type="text/deck-inline") and run after that
    recolouring, so their colours follow the theme too;
  * the theme button stores the choice and reloads at the same slide (the hash is kept).
  * assets/bg_light.jpg: the background map for the light theme, in light green.
The page is the same file for both themes; ?theme=light also works for the PDF export (index.html?export&theme=light).
"""
import json, re, sys
from pathlib import Path

import make_light as ML

D = Path(__file__).resolve().parent.parent
DARK = D / 'src/index_dark.html'
MARK = '<!-- themed: src/make_themed.py -->'


def bg_light():
    # the blurred map behind the dark slides, redrawn as a pale green map for the light theme:
    # dark ground -> near white, bright tracks -> soft green, so it reads like a printed map
    import numpy as np
    from PIL import Image, ImageFilter
    im = Image.open(D / 'assets/bg_blur.jpg').convert('L').filter(ImageFilter.GaussianBlur(1.2))
    g = np.asarray(im, dtype=np.float32) / 255
    lo, hi = np.percentile(g, 2), np.percentile(g, 99.5)
    g = np.clip((g - lo) / (hi - lo), 0, 1) ** 0.9
    paper = np.array([246, 250, 241], np.float32)    # lightest: ground, sky
    ink = np.array([168, 201, 138], np.float32)      # darkest: tracks, bright ground
    rgb = paper + (ink - paper) * g[..., None]
    Image.fromarray(rgb.round().astype(np.uint8), 'RGB').save(D / 'assets/bg_light.jpg', quality=90)


def colour_table(body, skip_ids):
    # every colour literal in the slide markup -> its light-theme value (same rule as make_light.py)
    t = {}
    for m in ML.HEX.finditer(body):
        if m.group(1) not in skip_ids:
            t[m.group(0)] = ML.conv_hex(m, '', skip_ids)   # empty text: href check is done in the browser
    for m in ML.RGB.finditer(body):
        t[m.group(0)] = ML.conv_rgb(m)
    return {k: v for k, v in t.items() if k != v}


HEAD_JS = r"""<script>
(function(){
  var q=/[?&]theme=(light|dark)\b/.exec(location.search),t=q&&q[1];
  if(!t){try{t=localStorage.getItem("deck-theme")}catch(e){}}
  var L=t==="light";window.DECK_THEME=L?"light":"dark";document.documentElement.setAttribute("data-theme",window.DECK_THEME);
  var css=%CSS%;
  for(var i=0;i<css.length;i++)document.write('<link rel="stylesheet" href="'+(L?"L_":"")+css[i]+'">');
  if(L)document.write('<link rel="stylesheet" href="light.css">');
})();
</script>
<style>
#theme-btn{position:fixed;top:14px;right:14px;z-index:2147483000;width:44px;height:44px;border-radius:50%;padding:0;display:flex;align-items:center;justify-content:center;
  cursor:pointer;border:1px solid rgba(140,198,63,.55);background:rgba(12,16,15,.72);color:#C7F08A;box-shadow:0 2px 10px rgba(0,0,0,.35);
  opacity:.9;transition:opacity .4s,transform .15s;font:0/0 a}
html[data-theme=light] #theme-btn{background:rgba(255,255,255,.85);color:#486B19;border-color:rgba(72,107,25,.5);box-shadow:0 2px 10px rgba(0,0,0,.15)}
#theme-btn:hover{opacity:1;transform:scale(1.06)}
#theme-btn.idle{opacity:0;pointer-events:none}
#theme-btn svg{width:22px;height:22px}
html[data-theme=dark] #theme-btn .moon,html[data-theme=light] #theme-btn .sun{display:none}
html.export #theme-btn{display:none}
@media print{#theme-btn{display:none}}
</style>
"""

BUTTON = """<button id="theme-btn" type="button" title="Switch to the light / dark theme (T)" aria-label="Switch theme">
<svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4.2"/><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8"/></svg>
<svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"><path d="M20.5 14.2A8.5 8.5 0 0 1 9.8 3.5a8.5 8.5 0 1 0 10.7 10.7z"/></svg>
</button>
"""

TAIL_JS = r"""<script>
(function(){
  var L=window.DECK_THEME==="light",doc=document;
  if(L){
    var M=%TABLE%;
    var RE=/(?<![\w&])#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})(?![\w-])|rgba?\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}\s*(?:,\s*[\d.]+\s*)?\)/g;
    var rc=function(s){return s.replace(RE,function(m){return M.hasOwnProperty(m)?M[m]:m})};
    var skip=/(^|:)href$|^src$|^id$/i;
    doc.querySelectorAll("#viewport, #viewport *").forEach(function(el){
      for(var i=0,A=el.attributes;i<A.length;i++){var a=A[i];if(skip.test(a.name))continue;var v=rc(a.value);if(v!==a.value)el.setAttribute(a.name,v);}
      if(el.tagName==="STYLE")el.textContent=rc(el.textContent);
    });
    // block figures (p.num): wrap the text so the dark box (light.css) hugs it instead of filling the line
    doc.querySelectorAll("#viewport .num").forEach(function(el){
      if(getComputedStyle(el).display==="inline")return;
      var w=doc.createElement("span");w.className="numbox";while(el.firstChild)w.appendChild(el.firstChild);el.appendChild(w);
    });
    doc.querySelectorAll('img[src="assets/ideaforge_logo.png"]').forEach(function(im){im.src="assets/ideaforge_logo_light.png"});
  }
  doc.querySelectorAll('script[type="text/deck-inline"]').forEach(function(s){
    var n=doc.createElement("script");n.text=L?rc(s.text):s.text;s.parentNode.insertBefore(n,s.nextSibling);
  });
  var js=%JS%;
  for(var i=0;i<js.length;i++)doc.write('<script src="js/'+(L&&js[i][1]?"L_":"")+js[i][0]+'"><\/script>');

  var btn=doc.getElementById("theme-btn"),idle;
  function flip(){
    var next=L?"dark":"light";try{localStorage.setItem("deck-theme",next)}catch(e){}
    var u=new URL(location.href);u.searchParams.set("theme",next);location.replace(u.href);
  }
  ["pointerdown","mousedown","click"].forEach(function(t){btn.addEventListener(t,function(e){e.stopPropagation();if(t==="click")flip();})});
  addEventListener("keydown",function(e){
    if((e.key==="t"||e.key==="T")&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&!(e.target&&e.target.isContentEditable)&&!window.EDITING){e.preventDefault();flip();}
  });
  // fades out after a few seconds without the mouse moving, so it stays off the slides while presenting
  function wake(){btn.classList.remove("idle");clearTimeout(idle);idle=setTimeout(function(){btn.classList.add("idle")},2500);}
  addEventListener("mousemove",wake);wake();

  // light theme: every piece of slide text gets a box (span.tbg, styled in light.css) so it reads on the green map.
  // Dark text -> pale box, light text -> dark box. Text already on a solid surface (cards, bars, buttons) and the
  // big figures (.num, boxed by light.css) are left alone. Runs after the deck scripts (DOMContentLoaded), and a
  // MutationObserver boxes text the animations add later. Edit mode (E) saves innerHTML, so the boxes are removed
  // before it starts.
  if(L){
    var SKIP="script,style,svg,canvas,textarea,input,select,button,#nav,#audit,#shut,#theme-btn,#editbar,.num,.numbox,.tbg",solidC=new Map(),on=true,mo;
    var rgba=function(c){var m=/rgba?\(([^)]+)\)/.exec(c);if(!m)return null;var p=m[1].split(",").map(parseFloat);if(p.length<4)p[3]=1;return p;};
    var solid=function(el){
      var top=el;
      for(;el&&!el.classList.contains("slide");el=el.parentElement){
        if(solidC.has(el))return solidC.get(el);
        var b=rgba(getComputedStyle(el).backgroundColor);if(b&&b[3]>=.6){solidC.set(top,true);return true;}
      }
      solidC.set(top,false);return false;
    };
    var box=function(root){
      if(!on||!root)return;
      var w=doc.createTreeWalker(root,NodeFilter.SHOW_TEXT,{acceptNode:function(n){
        if(!/\S/.test(n.data))return 2;var p=n.parentElement;return p&&p.closest(".slide")&&!p.closest(SKIP)?1:2;}}),list=[],n;
      while((n=w.nextNode()))list.push(n);
      list.forEach(function(n){
        var p=n.parentElement;if(solid(p))return;var c=rgba(getComputedStyle(p).color)||[0,0,0];
        var s=doc.createElement("span");s.className=c[0]*.299+c[1]*.587+c[2]*.114>150?"tbg tbg-d":"tbg";
        n.parentNode.insertBefore(s,n);s.appendChild(n);
      });
    };
    doc.addEventListener("DOMContentLoaded",function(){
      box(doc.getElementById("stage"));
      var q=new Set(),raf=0;
      mo=new MutationObserver(function(ms){
        ms.forEach(function(m){m.addedNodes.forEach(function(n){var t=n.nodeType===3?n.parentElement:n;if(t&&t.nodeType===1&&!t.closest(".tbg"))q.add(t);});});
        if(q.size&&!raf)raf=requestAnimationFrame(function(){raf=0;var a=[...q];q.clear();solidC.clear();a.forEach(function(t){if(t.isConnected)box(t);});});
      });
      mo.observe(doc.getElementById("stage"),{childList:true,subtree:true});
    });
    addEventListener("keydown",function(e){
      if((e.key==="e"||e.key==="E")&&!e.ctrlKey&&!e.metaKey&&!e.altKey&&on&&!(e.target&&e.target.isContentEditable)){
        on=false;if(mo)mo.disconnect();
        doc.querySelectorAll(".tbg").forEach(function(s){var p=s.parentNode;while(s.firstChild)p.insertBefore(s.firstChild,s);p.removeChild(s);p.normalize();});
      }
    },true);
  }
})();
</script>
"""


def unthemed(html):
    # the themed page back to the plain dark page build10.py writes (exact inverse of main), so edits made
    # straight in the themed index.html are kept when this script runs again
    if MARK not in html:
        return html
    html = html.replace('\n' + MARK, '', 1)
    h0 = html.index('<script>\n(function(){\n  var q=')
    h1 = html.index('</style>\n', h0) + len('</style>\n')
    css = json.loads(re.search(r'var css=(\[.*?\]);', html[h0:h1]).group(1))
    html = html[:h0] + ''.join(f'<link rel="stylesheet" href="{c}">\n' for c in css) + html[h1:]
    t0 = html.index('<button id="theme-btn"')
    t1 = html.index('</body>', t0)
    js = json.loads(re.search(r'var js=(\[.*?\]);', html[t0:t1]).group(1))
    html = html[:t0] + ''.join(f'<script src="js/{j[0]}"></script>\n' for j in js) + html[t1:]
    return html.replace('<script type="text/deck-inline">', '<script>')


def main():
    # the dark source is always taken from index.html itself (a fresh build10.py page, or the themed page with any
    # edits made in it); src/index_dark.html is a copy of it, kept for reference and for make_light.py
    html = unthemed((D / 'index.html').read_text(encoding='utf-8'))
    DARK.write_text(html, encoding='utf-8')
    ML.main(DARK, write_html=False)                # L_*.css, js/L_*.js, light logo
    bg_light()

    skip_ids = set(re.findall(r'\bid="([0-9a-fA-F]{3,8})"', html))
    a, b = html.index('<body>'), html.index('</body>')
    body = html[a:b]

    links = re.findall(r'<link rel="stylesheet" href="([^"]+)">\n?', html)
    assert links and all(not h.startswith(('L_', 'http')) for h in links), links
    html = re.sub(r'<link rel="stylesheet" href="[^"]+">\n?', '', html)
    html = html.replace('</head>', HEAD_JS.replace('%CSS%', json.dumps(links)) + '</head>', 1)

    srcs = re.findall(r'<script src="js/([^"]+)"></script>\n?', html)
    assert srcs, 'no scripts'
    html = re.sub(r'<script src="js/[^"]+"></script>\n?', '', html)
    n_inline = html.count('<script>')
    html = html.replace('<script>', '<script type="text/deck-inline">')
    html = html.replace('<script type="text/deck-inline">\n(function(){\n  var q=', '<script>\n(function(){\n  var q=', 1)  # the head script
    # scripts with no colours (data, edits) are the same in both themes: drop their L_ copy and load the original
    js = []
    for sname in srcs:
        f = sname.split('?')[0]
        lp, op = D / 'js' / ('L_' + f), D / 'js' / f
        same = lp.read_bytes() == op.read_bytes()
        if same:
            lp.unlink()
        js.append([sname, not same])
    tail = TAIL_JS.replace('%TABLE%', json.dumps(colour_table(body, skip_ids), separators=(',', ':'))).replace('%JS%', json.dumps(js))
    html = html.replace('</body>', BUTTON + tail + '</body>', 1)
    html = html.replace('<html lang="en">', '<html lang="en">\n' + MARK, 1)
    (D / 'index.html').write_text(html, encoding='utf-8')
    old = D / 'light.html'
    if old.exists():
        old.unlink()
    print(f'index.html: {len(links)} css, {len(srcs)} js, {n_inline - 1} inline scripts held back, '
          f'{len(colour_table(body, skip_ids))} colours in the light table')


if __name__ == '__main__':
    sys.exit(main())
