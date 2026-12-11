"""Add slide transitions and entrance builds to the pptxgenjs deck.

Transition and timing XML follow the OOXML shapes PowerPoint writes (and that
ppt-master's pptx_transitions.py / pptx_animations.py emit):
  <p:sld> children order: cSld, clrMapOvr, transition, timing.
Morph uses mc:AlternateContent with a fade fallback.

Objects are animated by objectName: a<group><kind>_<n>, kind '' fade, 'w' wipe, 'z' zoom.
Slide trigger 'auto': every group plays in sequence when the slide appears.
Slide trigger 'click': group 1 plays on entry, each later group on a click.
"""
import json, re, sys, zipfile, shutil, os

src, dst = sys.argv[1], sys.argv[2]
cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "motion.json")))
P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
P159 = "http://schemas.microsoft.com/office/powerpoint/2015/09/main"
MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"


def transition_xml(kind):
    if kind == "morph":
        return (f'<mc:AlternateContent xmlns:mc="{MC}">'
                f'<mc:Choice xmlns:p159="{P159}" Requires="p159">'
                f'<p:transition spd="slow" xmlns:p14="{P14}" p14:dur="1200"><p159:morph option="byObject"/></p:transition>'
                f'</mc:Choice><mc:Fallback><p:transition spd="slow"><p:fade/></p:transition></mc:Fallback>'
                f'</mc:AlternateContent>')
    if kind == "push":
        return '<p:transition spd="slow"><p:push dir="u"/></p:transition>'
    return '<p:transition spd="med"><p:fade/></p:transition>'


class Ids:
    def __init__(self):
        self.n = 2

    def next(self):
        self.n += 1
        return self.n


def effect(ids, spid, kind, node_type, delay, dur=450):
    eid = ids.next()
    set_id = ids.next()
    vis = (f'<p:set><p:cBhvr><p:cTn id="{set_id}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
           f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr>'
           f'<p:to><p:strVal val="visible"/></p:to></p:set>')
    if kind == "w":
        preset, sub = 22, 8
        body = vis + (f'<p:animEffect transition="in" filter="wipe(left)"><p:cBhvr><p:cTn id="{ids.next()}" dur="{dur + 150}"/>'
                      f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>')
    elif kind == "z":
        preset, sub = 53, 16
        anim = ""
        for attr in ("ppt_w", "ppt_h"):
            anim += (f'<p:anim calcmode="lin" valueType="num"><p:cBhvr><p:cTn id="{ids.next()}" dur="{dur}" fill="hold"/>'
                     f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl><p:attrNameLst><p:attrName>{attr}</p:attrName></p:attrNameLst></p:cBhvr>'
                     f'<p:tavLst><p:tav tm="0"><p:val><p:fltVal val="0"/></p:val></p:tav>'
                     f'<p:tav tm="100000"><p:val><p:strVal val="#{attr}"/></p:val></p:tav></p:tavLst></p:anim>')
        body = vis + anim + (f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{ids.next()}" dur="{dur}"/>'
                             f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>')
    else:
        preset, sub = 10, 0
        body = vis + (f'<p:animEffect transition="in" filter="fade"><p:cBhvr><p:cTn id="{ids.next()}" dur="{dur}"/>'
                      f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:animEffect>')
    return (f'<p:par><p:cTn id="{eid}" presetID="{preset}" presetClass="entr" presetSubtype="{sub}" fill="hold" nodeType="{node_type}">'
            f'<p:stCondLst><p:cond delay="{delay}"/></p:stCondLst><p:childTnLst>{body}</p:childTnLst></p:cTn></p:par>')


def timing_xml(groups, trigger, vids=(), vid_ms=6000):
    """groups: sorted list of (g, [(spid, kind), ...])"""
    if not groups and not vids:
        return ""
    ids = Ids()
    outers = []
    # first block: plays automatically on slide entry
    auto_groups = groups if trigger == "auto" else groups[:1]
    click_groups = [] if trigger == "auto" else groups[1:]
    o_id, i_id = ids.next(), ids.next()
    effs = []
    first = True
    for gi, (g, members) in enumerate(auto_groups):
        for j, (spid, kind) in enumerate(members):
            effs.append(effect(ids, spid, kind, "afterEffect" if first else "withEffect", gi * 160 + j * 25))
            first = False
    for v in vids:  # start each video automatically, shortly after the slide appears
        vid_id, cmd_id = ids.next(), ids.next()
        effs.append(f'<p:par><p:cTn id="{vid_id}" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="{"afterEffect" if first else "withEffect"}">'
                    f'<p:stCondLst><p:cond delay="300"/></p:stCondLst><p:childTnLst><p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr>'
                    f'<p:cTn id="{cmd_id}" dur="{vid_ms}" fill="hold"/><p:tgtEl><p:spTgt spid="{v}"/></p:tgtEl></p:cBhvr></p:cmd></p:childTnLst></p:cTn></p:par>')
        first = False
    outers.append(f'<p:par><p:cTn id="{o_id}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/>'
                  f'<p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
                  f'<p:par><p:cTn id="{i_id}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst>'
                  f'<p:childTnLst>{"".join(effs)}</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>')
    for g, members in click_groups:
        o_id, i_id = ids.next(), ids.next()
        effs = [effect(ids, spid, kind, "clickEffect" if j == 0 else "withEffect", j * 25) for j, (spid, kind) in enumerate(members)]
        outers.append(f'<p:par><p:cTn id="{o_id}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst><p:childTnLst>'
                      f'<p:par><p:cTn id="{i_id}" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst>'
                      f'<p:childTnLst>{"".join(effs)}</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>')
    return ('<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
            '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
            + "".join(outers) +
            '</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
            '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
            + "".join(f'<p:video><p:cMediaNode vol="80000"><p:cTn id="{ids.next()}" fill="hold" display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn>'
                      f'<p:tgtEl><p:spTgt spid="{v}"/></p:tgtEl></p:cMediaNode></p:video>' for v in vids) +
            '</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')


zin = zipfile.ZipFile(src)
zout = zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED)
stats = []
for item in [i for i in zin.infolist() if not i.filename.endswith("/")]:
    data = zin.read(item.filename)
    m = re.fullmatch(r"ppt/slides/slide(\d+)\.xml", item.filename)
    if m:
        n = int(m.group(1))
        sc = next(x for x in cfg["slides"] if x["n"] == n)
        xml = data.decode("utf8")
        groups = {}
        for el in re.finditer(r'<p:cNvPr id="(\d+)" name="(a(\d+)([wz]?)_\d+)"', xml):
            spid, _, g, kind = el.group(1), el.group(2), int(el.group(3)), el.group(4)
            groups.setdefault(g, []).append((spid, kind))
        glist = sorted(groups.items())
        tx = transition_xml(sc["transition"])
        vids = re.findall(r'<p:cNvPr id="(\d+)" name="vid_\d+"', xml)
        tm = timing_xml(glist, sc["trigger"], vids, 7000)
        assert "<p:transition" not in xml and "<p:timing" not in xml
        if "</p:clrMapOvr>" in xml:
            xml = xml.replace("</p:clrMapOvr>", "</p:clrMapOvr>" + tx + tm, 1)
        else:
            xml = xml.replace("</p:cSld>", "</p:cSld>" + tx + tm, 1)
        data = xml.encode("utf8")
        stats.append((n, sc["transition"], sc["trigger"], len(glist), sum(len(v) for v in groups.values())))
    zout.writestr(item, data)
zout.close()
for s in stats:
    print("slide %2d  %-6s %-5s groups=%2d objects=%3d" % s)
