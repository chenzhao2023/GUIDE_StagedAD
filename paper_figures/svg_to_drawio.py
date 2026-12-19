"""Convert the hand-written architecture SVG into a native draw.io file with editable shapes.

Handles only what that SVG uses: rect, polygon (diamond), circle, text, line, path.
Centered text that falls inside a small box becomes that box's label; everything else
becomes a free-standing text cell. Lines and paths become floating edges.
"""
import re
import sys
import xml.etree.ElementTree as ET
from html import escape

NS = "{http://www.w3.org/2000/svg}"

CLASS_STYLE = {
    "sand": ("#F8E8D1", "#E3CBA6"), "red": ("#B95756", "#9A4443"),
    "pet": ("#2A4C65", "none"), "smk": ("#3B4338", "none"), "box": ("#D0DCDD", "#7E9396"), "card": ("#ffffff", "#7E9396"),
}
TEXT_STYLE = {  # class -> (size, bold, color)
    "lab": (15, True, "#1f2a30"), "in1": (15, True, "#ffffff"), "in2": (12, False, "#e8eef2"),
    "bt": (12.5, False, "#1f2a30"), "btb": (12.5, True, "#1f2a30"),
    "ann": (12, False, "#3B4338"), "annw": (12, False, "#FBEDEC"),
    "hd": (13, True, "#3B4338"), "hdw": (13, True, "#FBEDEC"),
}
BAND_MIN_WIDTH = 400


def f(v, d=0.0):
    return float(v) if v is not None else d


def text_props(el):
    size, bold, color = TEXT_STYLE.get(el.get("class", ""), (12, False, "#000000"))
    if el.get("font-weight") == "700":
        bold = True
    return size, bold, color


def main(src, dst):
    root = ET.parse(src).getroot()
    shapes, texts, edges = [], [], []
    for el in root.iter():
        tag = el.tag.replace(NS, "")
        cls = el.get("class", "")
        if tag == "rect" and el.get("width") not in ("1200",):
            fill, stroke = CLASS_STYLE.get(cls, (el.get("fill", "#ffffff"), el.get("stroke", "none")))
            shapes.append(dict(kind="rect", x=f(el.get("x")), y=f(el.get("y")), w=f(el.get("width")),
                               h=f(el.get("height")), rounded=f(el.get("rx")) > 0, fill=fill,
                               stroke=stroke, labels=[], dashed=el.get("stroke-dasharray") is not None))
        elif tag == "polygon":
            pts = [tuple(map(float, p.split(","))) for p in el.get("points").split()]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            fill, stroke = CLASS_STYLE.get(cls, ("#ffffff", "#000000"))
            shapes.append(dict(kind="rhombus", x=min(xs), y=min(ys), w=max(xs) - min(xs),
                               h=max(ys) - min(ys), fill=fill, stroke=stroke, labels=[]))
        elif tag == "circle":
            r = f(el.get("r"))
            shapes.append(dict(kind="ellipse", x=f(el.get("cx")) - r, y=f(el.get("cy")) - r, w=2 * r,
                               h=2 * r, fill=el.get("fill", "#ffffff"), stroke="none", labels=[]))
        elif tag == "text":
            texts.append(dict(x=f(el.get("x")), y=f(el.get("y")), s=el.text or "",
                              anchor=el.get("text-anchor", "start"), props=text_props(el)))
        elif tag in ("line", "path"):
            if tag == "line":
                pts = [(f(el.get("x1")), f(el.get("y1"))), (f(el.get("x2")), f(el.get("y2")))]
            else:
                nums = list(map(float, re.findall(r"-?\d+\.?\d*", el.get("d"))))
                pts = list(zip(nums[0::2], nums[1::2]))
                if "C" in el.get("d"):  # cubic: keep start and end only
                    pts = [pts[0], pts[-1]]
            white = cls in ("lnw", "dashw") or el.get("stroke") == "#FBEDEC"
            color = "#FBEDEC" if white else el.get("stroke", "#3B4338")
            width = el.get("stroke-width", "1.5")
            edges.append(dict(pts=pts, color=color, width=width, dashed=cls.startswith("dash"),
                              arrow_end=el.get("marker-end") is not None,
                              arrow_start=el.get("marker-start") is not None))

    # attach centered text to the smallest non-band shape that contains it
    free = []
    for t in texts:
        host = None
        if t["anchor"] == "middle":
            cands = [s for s in shapes if s["w"] < BAND_MIN_WIDTH and s["kind"] != "ellipse"
                     and s["x"] <= t["x"] <= s["x"] + s["w"] and s["y"] <= t["y"] - 4 <= s["y"] + s["h"]]
            if cands:
                host = min(cands, key=lambda s: s["w"] * s["h"])
        (host["labels"] if host else free).append(t)

    cells, nid = [], 2

    def span(t):
        size, bold, color = t["props"]
        wt = "bold" if bold else "normal"
        return (f'<span style="font-size:{size}px;font-weight:{wt};color:{color}">'
                f'{escape(t["s"])}</span>')

    for s in shapes:
        label = "<br>".join(span(t) for t in sorted(s["labels"], key=lambda t: t["y"]))
        base = {"rect": "rounded=%d;arcSize=12;" % s.get("rounded", False), "rhombus": "rhombus;",
                "ellipse": "ellipse;"}[s["kind"]]
        style = (f"{base}whiteSpace=wrap;html=1;fillColor={s['fill']};strokeColor={s['stroke']};"
                 f"fontFamily=Helvetica;verticalAlign=middle;align=center;dashed={int(s.get('dashed', False))};")
        cells.append(f'<mxCell id="{nid}" value="{escape(label)}" style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{s["x"]}" y="{s["y"]}" width="{s["w"]}" height="{s["h"]}" as="geometry"/></mxCell>')
        nid += 1

    for t in free:
        size = t["props"][0]
        w = max(20.0, len(t["s"]) * size * 0.58)
        x = t["x"] - w / 2 if t["anchor"] == "middle" else (t["x"] - w if t["anchor"] == "end" else t["x"])
        align = {"middle": "center", "end": "right"}.get(t["anchor"], "left")
        style = f"text;html=1;align={align};verticalAlign=middle;fontFamily=Helvetica;spacing=0;"
        cells.append(f'<mxCell id="{nid}" value="{escape(span(t))}" style="{style}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{t["y"] - size}" width="{w}" height="{size * 1.4}" as="geometry"/></mxCell>')
        nid += 1

    for e in edges:
        (x1, y1), (x2, y2) = e["pts"][0], e["pts"][-1]
        mid = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in e["pts"][1:-1])
        style = (f"endArrow={'block' if e['arrow_end'] else 'none'};startArrow={'block' if e['arrow_start'] else 'none'};"
                 f"endFill=1;startFill=1;endSize=5;startSize=5;html=1;rounded=0;strokeColor={e['color']};strokeWidth={e['width']};dashed={int(e['dashed'])};")
        pts = f'<Array as="points">{mid}</Array>' if mid else ""
        cells.append(f'<mxCell id="{nid}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                     f'<mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/>{pts}'
                     f'</mxGeometry></mxCell>')
        nid += 1

    w, h = root.get("width"), root.get("height")
    xml = (f'<mxfile host="app.diagrams.net"><diagram name="UDD architecture">'
           f'<mxGraphModel dx="{w}" dy="{h}" grid="1" gridSize="10" guides="1" page="1" pageWidth="{w}" '
           f'pageHeight="{h}" background="#ffffff"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
           + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
    open(dst, "w", encoding="utf-8").write(xml)
    print(f"{len(shapes)} shapes, {len(free)} free texts, {len(edges)} edges -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
