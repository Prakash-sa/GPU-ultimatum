"""Draw a diagram once, get two outputs: an editable .excalidraw file and a PNG in the same
hand-drawn style for the site.

    d = Diagram("llm-serving", width=1200, height=700)
    gw = d.box(40, 60, 180, 70, "API gateway", "blue")
    rt = d.box(300, 60, 180, 70, "router", "violet")
    d.arrow(gw, rt, "requests")
    d.save(Path("docs/assets/excalidraw"))     # llm-serving.excalidraw + llm-serving.png

Coordinates are Excalidraw's: pixels, origin top-left, y pointing down. The .excalidraw
file opens at https://excalidraw.com (File > Open) and can be edited there; the PNG is
drawn with matplotlib using Excalifont (OFL, scripts/fonts/) and sketchy strokes, so it
looks like the Excalidraw export without needing a browser.
"""
import json
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, patches  # noqa: E402

FONT_FILE = Path(__file__).resolve().parent / "fonts" / "Excalifont-Regular.ttf"
font_manager.fontManager.addfont(str(FONT_FILE))
FONT = font_manager.FontProperties(fname=str(FONT_FILE)).get_name()

INK = "#1e1e1e"
# Excalidraw's palette: (background, stroke)
COLORS = {
    "blue": ("#a5d8ff", "#1971c2"), "green": ("#b2f2bb", "#2f9e44"), "yellow": ("#ffec99", "#f08c00"),
    "red": ("#ffc9c9", "#e03131"), "violet": ("#d0bfff", "#6741d9"), "orange": ("#ffd8a8", "#e8590c"),
    "teal": ("#96f2d7", "#0c8599"), "gray": ("#e9ecef", "#868e96"), "white": ("#ffffff", INK),
    "none": ("transparent", INK),
}


class Diagram:
    def __init__(self, name, width, height, title=None):
        self.name, self.width, self.height = name, width, height
        self.elements = []
        self.rng = random.Random(name)            # same seeds every run: stable output
        self.n = 0
        if title:
            self.text(20, 14, title, size=28)

    # ------------------------------------------------------------------ element helpers

    def _id(self, kind):
        self.n += 1
        return f"{self.name}-{kind}-{self.n}"

    def _base(self, kind, x, y, w, h, stroke=INK, bg="transparent", dashed=False, fill="solid"):
        return {
            "id": self._id(kind), "type": kind, "x": x, "y": y, "width": w, "height": h, "angle": 0,
            "strokeColor": stroke, "backgroundColor": bg, "fillStyle": fill, "strokeWidth": 2,
            "strokeStyle": "dashed" if dashed else "solid", "roughness": 1, "opacity": 100,
            "groupIds": [], "frameId": None, "roundness": {"type": 3} if kind == "rectangle" else None,
            "seed": self.rng.randrange(1, 2**31), "version": 1, "versionNonce": self.rng.randrange(1, 2**31),
            "isDeleted": False, "boundElements": [], "updated": 1, "link": None, "locked": False,
        }

    def _label(self, container, text, size, align="center", valign="middle", color=INK):
        x, y, w, h = container["x"], container["y"], container["width"], container["height"]
        lines = text.split("\n")
        th = size * 1.25 * len(lines)
        t = self._base("text", x + 6, y + (h - th) / 2, w - 12, th, stroke=color)
        t.update({"text": text, "originalText": text, "fontSize": size, "fontFamily": 5,
                  "textAlign": align, "verticalAlign": valign, "containerId": container["id"],
                  "autoResize": True, "lineHeight": 1.25, "roundness": None})
        container["boundElements"].append({"type": "text", "id": t["id"]})
        self.elements.append(t)
        return t

    def box(self, x, y, w, h, text="", color="white", size=18, shape="rectangle", dashed=False):
        bg, stroke = COLORS[color]
        e = self._base(shape, x, y, w, h, stroke=stroke if color not in ("white", "none") else INK,
                       bg=bg, dashed=dashed, fill="solid" if color != "none" else "solid")
        self.elements.append(e)
        if text:
            self._label(e, text, size)
        return e

    def ellipse(self, x, y, w, h, text="", color="white", size=18):
        return self.box(x, y, w, h, text, color, size, shape="ellipse")

    def diamond(self, x, y, w, h, text="", color="white", size=16):
        return self.box(x, y, w, h, text, color, size, shape="diamond")

    def frame(self, x, y, w, h, label, color="gray"):
        """A dashed group outline with a label on top-left (drawn first, behind boxes)."""
        bg, stroke = COLORS[color]
        e = self._base("rectangle", x, y, w, h, stroke=stroke, bg="transparent", dashed=True)
        self.elements.insert(0, e)
        self.text(x + 10, y - 30, label, size=18, color=stroke)
        return e

    def text(self, x, y, text, size=18, color=INK):
        lines = text.split("\n")
        w = max(len(s) for s in lines) * size * 0.52
        t = self._base("text", x, y, w, size * 1.25 * len(lines), stroke=color)
        t.update({"text": text, "originalText": text, "fontSize": size, "fontFamily": 5, "textAlign": "left",
                  "verticalAlign": "top", "containerId": None, "autoResize": True, "lineHeight": 1.25,
                  "roundness": None})
        self.elements.append(t)
        return t

    @staticmethod
    def _edge_point(e, tx, ty):
        """Where the line from e's centre towards (tx, ty) leaves e's outline."""
        cx, cy = e["x"] + e["width"] / 2, e["y"] + e["height"] / 2
        dx, dy = tx - cx, ty - cy
        if dx == 0 and dy == 0:
            return cx, cy
        hw, hh = e["width"] / 2, e["height"] / 2
        if e["type"] == "ellipse":
            k = 1 / math.sqrt((dx / hw) ** 2 + (dy / hh) ** 2)
        elif e["type"] == "diamond":
            k = 1 / (abs(dx) / hw + abs(dy) / hh)
        else:
            k = min(hw / abs(dx) if dx else math.inf, hh / abs(dy) if dy else math.inf)
        return cx + dx * k, cy + dy * k

    def arrow(self, a, b, label="", color=INK, dashed=False, both=False, size=15, via=None):
        """Arrow from element a to element b (bound at both ends). via: optional list of
        intermediate (x, y) points for an elbow."""
        acx, acy = a["x"] + a["width"] / 2, a["y"] + a["height"] / 2
        bcx, bcy = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2
        first = via[0] if via else (bcx, bcy)
        last = via[-1] if via else (acx, acy)
        x0, y0 = self._edge_point(a, *first)
        x1, y1 = self._edge_point(b, *last)
        g = 6                                                    # gap like Excalidraw's binding gap
        ux, uy = (first[0] - x0, first[1] - y0)
        n = math.hypot(ux, uy) or 1
        x0, y0 = x0 + ux / n * g, y0 + uy / n * g
        vx, vy = (x1 - last[0], y1 - last[1])
        n = math.hypot(vx, vy) or 1
        x1, y1 = x1 - vx / n * g, y1 - vy / n * g
        pts = [(x0, y0)] + list(via or []) + [(x1, y1)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        e = self._base("arrow", x0, y0, max(xs) - min(xs), max(ys) - min(ys), stroke=color, dashed=dashed)
        e.update({"points": [[px - x0, py - y0] for px, py in pts], "lastCommittedPoint": None,
                  "startBinding": {"elementId": a["id"], "focus": 0, "gap": g},
                  "endBinding": {"elementId": b["id"], "focus": 0, "gap": g},
                  "startArrowhead": "arrow" if both else None, "endArrowhead": "arrow",
                  "elbowed": False, "roundness": {"type": 2}})
        a["boundElements"].append({"type": "arrow", "id": e["id"]})
        b["boundElements"].append({"type": "arrow", "id": e["id"]})
        self.elements.append(e)
        if label:
            mx, my = pts[len(pts) // 2 - 1] if len(pts) > 2 else ((x0 + x1) / 2, (y0 + y1) / 2)
            if len(pts) > 2:
                mx, my = (pts[len(pts) // 2 - 1][0] + pts[len(pts) // 2][0]) / 2, \
                         (pts[len(pts) // 2 - 1][1] + pts[len(pts) // 2][1]) / 2
            lines = label.split("\n")
            w = max(len(s) for s in lines) * size * 0.5
            h = size * 1.25 * len(lines)
            t = self._base("text", mx - w / 2, my - h / 2, w, h, stroke=color)
            t.update({"text": label, "originalText": label, "fontSize": size, "fontFamily": 5,
                      "textAlign": "center", "verticalAlign": "middle", "containerId": e["id"],
                      "autoResize": True, "lineHeight": 1.25, "roundness": None})
            e["boundElements"].append({"type": "text", "id": t["id"]})
            self.elements.append(t)
        return e

    # ------------------------------------------------------------------ output

    def to_json(self):
        return {"type": "excalidraw", "version": 2, "source": "https://excalidraw.com",
                "elements": self.elements,
                "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None}, "files": {}}

    def render(self, path, dpi=110):
        scale = 1 / 100                                     # 100 px -> 1 inch
        fig = plt.figure(figsize=(self.width * scale, self.height * scale))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, self.width)
        ax.set_ylim(self.height, 0)
        ax.set_aspect("equal")
        ax.axis("off")
        with plt.rc_context({"path.sketch": (0.8, 100, 1.4)}):
            by_id = {e["id"]: e for e in self.elements}
            for e in self.elements:
                self._draw(ax, e, by_id)
        fig.savefig(path, dpi=dpi, facecolor="white")
        plt.close(fig)

    def _draw(self, ax, e, by_id):
        ls = (0, (6, 5)) if e["strokeStyle"] == "dashed" else "-"
        fc = e["backgroundColor"] if e["backgroundColor"] != "transparent" else "none"
        kw = dict(edgecolor=e["strokeColor"], facecolor=fc, lw=1.8, ls=ls, joinstyle="round")
        x, y, w, h = e["x"], e["y"], e["width"], e["height"]
        if e["type"] == "rectangle":
            r = min(16, w / 4, h / 4)
            ax.add_patch(patches.FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r,
                                                boxstyle=f"round,pad={r}", **kw))
        elif e["type"] == "ellipse":
            ax.add_patch(patches.Ellipse((x + w / 2, y + h / 2), w, h, **kw))
        elif e["type"] == "diamond":
            ax.add_patch(patches.Polygon([(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h),
                                          (x, y + h / 2)], closed=True, **kw))
        elif e["type"] == "arrow":
            pts = [(x + px, y + py) for px, py in e["points"]]
            style = "<|-|>" if e["startArrowhead"] else "-|>"
            path = matplotlib.path.Path(pts, [matplotlib.path.Path.MOVETO] + [matplotlib.path.Path.LINETO] * (len(pts) - 1))
            ax.add_patch(patches.FancyArrowPatch(path=path, arrowstyle=style, mutation_scale=16,
                                                 color=e["strokeColor"], lw=1.8, ls=ls, shrinkA=0, shrinkB=0))
        elif e["type"] == "text":
            size = e["fontSize"] * 0.72                     # px -> pt at 100 px/inch
            with plt.rc_context({"path.sketch": None}):
                if e["containerId"]:
                    c = by_id[e["containerId"]]
                    if c["type"] == "arrow":
                        cx, cy = e["x"] + e["width"] / 2, e["y"] + e["height"] / 2
                        ax.text(cx, cy, e["text"], ha="center", va="center", fontsize=size, family=FONT,
                                color=e["strokeColor"],
                                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
                    else:
                        ax.text(c["x"] + c["width"] / 2, c["y"] + c["height"] / 2, e["text"], ha="center",
                                va="center", fontsize=size, family=FONT, color=e["strokeColor"],
                                linespacing=1.15)
                else:
                    ax.text(x, y, e["text"], ha="left", va="top", fontsize=size, family=FONT,
                            color=e["strokeColor"], linespacing=1.15)

    def save(self, outdir):
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / f"{self.name}.excalidraw").write_text(json.dumps(self.to_json(), indent=1))
        self.render(outdir / f"{self.name}.png")
        print(f"wrote {self.name}.excalidraw + .png")
