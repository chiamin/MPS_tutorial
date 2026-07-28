"""Draw all tensor-network diagrams for Chapter 1.

Run from inside ch1/imag/ :  python draw.py
Outputs the PNGs next to this script.

Rules (see ../../CLAUDE.md):
- Legs/bonds are drawn to the node center, but the node is drawn ON TOP (higher zorder)
  with a solid fill, so it covers the part of the line inside it. Visually the bond meets
  the node edge. Open nodes are filled white so the covered line does not show through.
- Leave enough whitespace; use matplotlib's default font.
- Style: open (white-filled) black nodes, black legs, blue labels/arrows.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BLUE = "#1f6fd6"
LW = 1.6
Z_LINE = 1      # legs/bonds
Z_NODE = 3      # nodes drawn on top, covering the line ends


# ---------- shared helpers ----------
def new_ax(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect("equal"); ax.axis("off")
    return fig, ax

def node(ax, x, y, r=0.13, filled=False):
    """Open nodes are filled white (not transparent) so they cover the line ends
    that run underneath them; filled nodes are solid blue."""
    if filled:
        kw = dict(fill=True, fc=BLUE, ec=BLUE, lw=LW, zorder=Z_NODE)
    else:
        kw = dict(fill=True, fc="white", ec="black", lw=LW, zorder=Z_NODE)
    ax.add_patch(plt.Circle((x, y), r, **kw))

def leg_from_edge(ax, x, y, dx, dy, length=0.55, r=0.13):
    """Leg drawn from the node CENTER outward; the node (higher zorder) covers the
    inner part, so the leg appears to meet the node edge. `length` is the visible part."""
    norm = (dx**2 + dy**2) ** 0.5
    ux, uy = dx / norm, dy / norm
    x1, y1 = x + ux * (r + length), y + uy * (r + length)
    ax.plot([x, x1], [y, y1], color="black", lw=LW, zorder=Z_LINE)

def bond_between(ax, x1, y1, x2, y2, r1=None, r2=None):
    """Bond connecting two nodes, drawn center to center; the nodes (higher zorder)
    cover its ends so it appears to meet both node edges."""
    ax.plot([x1, x2], [y1, y2], color="black", lw=LW, zorder=Z_LINE)

def arrow(ax, x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.2))

def bracket(ax, cx, cy, half_w, half_h, lw=1.4, tick=None):
    if tick is None:
        tick = half_w * 0.35
    for sx, b in [(-half_w, tick), (half_w, -tick)]:
        ax.plot([cx+sx, cx+sx], [cy-half_h, cy+half_h], color="black", lw=lw)
        ax.plot([cx+sx, cx+sx+b], [cy+half_h, cy+half_h], color="black", lw=lw)
        ax.plot([cx+sx, cx+sx+b], [cy-half_h, cy-half_h], color="black", lw=lw)


# ---------- 1. tensors.png ----------
def fig_tensors():
    rows = [
        (4.8, "scalar", "$C$",       []),
        (3.2, "vector", "$V_i$",     [(0, -1)]),
        (1.6, "matrix", "$M_{ij}$",  [(0, -1), (0, 1)]),
        (0.0, "tensor", "$T_{ijk}$", [(0, -1), (0, 1), (1, 0)]),
    ]
    fig, ax = new_ax(3.6, 5.0, (-0.5, 5.5), (-0.8, 5.6))
    nx = 0.4
    for y, name, sym, legs in rows:
        for dx, dy in legs:
            leg_from_edge(ax, nx, y, dx, dy)
        node(ax, nx, y)
        ax.text(2.2, y, sym, fontsize=17, ha="center", va="center")
        ax.text(4.4, y, name, fontsize=17, ha="center", va="center")
    fig.savefig("tensors.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------- 2. tensor_contraction.png ----------
def fig_contraction():
    fig, ax = new_ax(7.2, 4.0, (-0.5, 9.5), (-1.2, 4.5))
    R = 0.13

    # top: M_ik = sum_j A_ij B_jk
    yt = 3.3
    ax.text(1.8, yt, r"$M_{ik}=\sum_j A_{ij}B_{jk}$", fontsize=16, ha="center", va="center")
    xa, xb = 6.7, 7.9
    leg_from_edge(ax, xa, yt, -1, 0, length=0.77, r=R)   # i
    bond_between(ax, xa, yt, xb, yt, R, R)               # j
    leg_from_edge(ax, xb, yt, 1, 0, length=0.77, r=R)    # k
    node(ax, xa, yt, filled=True); node(ax, xb, yt, filled=True)
    ax.text(xa-1.1, yt, "i", color=BLUE, fontsize=15, ha="center", va="center")
    ax.text(xb+1.1, yt, "k", color=BLUE, fontsize=15, ha="center", va="center")
    ax.text((xa+xb)/2, yt+0.35, "j", color=BLUE, fontsize=15, ha="center", va="center")
    ax.text(xa, yt-0.4, "A", fontsize=14, ha="center", va="center")
    ax.text(xb, yt-0.4, "B", fontsize=14, ha="center", va="center")

    # bottom: triangle T_ikn
    yb = 0.7
    ax.text(1.8, yb, r"$T_{ikn}=\sum_{jqm} A_{ijm}B_{jkq}C_{mqn}$",
            fontsize=16, ha="center", va="center")
    Ax, Ay = 6.7, 0.2
    Bx, By = 8.1, 0.2
    Cx, Cy = 7.4, 1.4
    leg_from_edge(ax, Ax, Ay, -1, 0, length=0.77, r=R)   # i
    leg_from_edge(ax, Bx, By, 1, 0, length=0.77, r=R)    # k
    leg_from_edge(ax, Cx, Cy, 0, 1, length=0.77, r=R)    # n
    bond_between(ax, Ax, Ay, Bx, By, R, R)               # j
    bond_between(ax, Ax, Ay, Cx, Cy, R, R)               # m
    bond_between(ax, Bx, By, Cx, Cy, R, R)               # q
    for (px, py) in [(Ax, Ay), (Bx, By), (Cx, Cy)]:
        node(ax, px, py, filled=True)
    ax.text(Ax-1.1, Ay, "i", color=BLUE, fontsize=15, ha="center", va="center")
    ax.text(Bx+1.1, By, "k", color=BLUE, fontsize=15, ha="center", va="center")
    ax.text(Cx, Cy+1.1, "n", color=BLUE, fontsize=15, ha="center", va="center")
    ax.text((Ax+Bx)/2, Ay-0.35, "j", color=BLUE, fontsize=15, ha="center", va="center")
    ax.text((Ax+Cx)/2-0.25, (Ay+Cy)/2, "m", color=BLUE, fontsize=15, ha="center", va="center")
    ax.text((Bx+Cx)/2+0.25, (By+Cy)/2, "q", color=BLUE, fontsize=15, ha="center", va="center")
    ax.text(Ax-0.05, Ay-0.4, "A", fontsize=13, ha="center", va="top")
    ax.text(Bx+0.05, By-0.4, "B", fontsize=13, ha="center", va="top")
    ax.text(Cx+0.35, Cy, "C", fontsize=13, ha="left", va="center")
    fig.savefig("tensor_contraction.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------- 3. reshape.png ----------
def fig_reshape():
    fig, ax = new_ax(3.8, 4.0, (-1.3, 1.3), (-2.8, 1.8))
    R = 0.16   # bigger node circles

    # left node: two legs up/down, labelled 2
    lx, ly = -0.8, 0.6
    leg_from_edge(ax, lx, ly, 0, 1, length=0.52, r=R)
    leg_from_edge(ax, lx, ly, 0, -1, length=0.52, r=R)
    node(ax, lx, ly, r=R)
    ax.text(lx, ly + 0.88, "2", fontsize=14, ha="center")
    ax.text(lx, ly - 0.88, "2", fontsize=14, ha="center")

    arrow(ax, -0.35, 0.35, ly)

    # right node: single double-line leg, labelled 4
    rx, ry = 0.8, 0.6
    gap = 0.07
    for dx in (-gap, +gap):
        # drawn from the node center; the node (on top) covers the inner part
        ax.plot([rx+dx, rx+dx], [ry, ry+R+0.60], color="black", lw=LW, zorder=Z_LINE)
    node(ax, rx, ry, r=R)
    ax.text(rx, ry + 0.98, "4", fontsize=14, ha="center")

    # matrices below
    ax.text(lx - 0.16, -1.5, "1", fontsize=15, ha="center", va="center")
    ax.text(lx + 0.16, -1.5, "3", fontsize=15, ha="center", va="center")
    ax.text(lx - 0.16, -1.9, "2", fontsize=15, ha="center", va="center")
    ax.text(lx + 0.16, -1.9, "4", fontsize=15, ha="center", va="center")
    bracket(ax, lx, -1.7, half_w=0.34, half_h=0.40)
    for k, v in enumerate(["1", "2", "3", "4"]):
        ax.text(rx, -1.1 - k * 0.38, v, fontsize=15, ha="center", va="center")
    bracket(ax, rx, -1.67, half_w=0.18, half_h=0.74)
    fig.savefig("reshape.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------- 4. reshape2.png ----------
def fig_reshape2():
    fig, ax = new_ax(4.6, 2.2, (-0.5, 9.0), (-1.3, 1.3))
    R = 0.26   # bigger node circles

    # left: 4 diagonal legs labelled 2
    lx, ly = 0.8, 0.0
    for dx, dy, lblx, lbly in [(-1,1,-1.25,1.0),(1,1,1.25,1.0),
                               (-1,-1,-1.25,-1.0),(1,-1,1.25,-1.0)]:
        leg_from_edge(ax, lx, ly, dx, dy, length=0.6, r=R)
        ax.text(lx+lblx, ly+lbly, "2", fontsize=13, ha="center", va="center")
    node(ax, lx, ly, r=R)

    arrow(ax, 2.4, 3.6, 0.0)

    # right: 4 = O = 4 (double legs both sides)
    rx, ry = 6.2, 0.0
    gap = 0.10
    for dy in (-gap, +gap):
        # each double line runs through the node center; the node (on top) covers it
        ax.plot([rx-R-0.9, rx], [ry+dy, ry+dy], color="black", lw=LW, zorder=Z_LINE)
        ax.plot([rx, rx+R+0.9], [ry+dy, ry+dy], color="black", lw=LW, zorder=Z_LINE)
    node(ax, rx, ry, r=R)
    leg_end = R + 0.9          # double lines reach rx ± leg_end
    ax.text(rx - leg_end - 0.35, ry, "4", fontsize=14, ha="center", va="center")
    ax.text(rx + leg_end + 0.35, ry, "4", fontsize=14, ha="center", va="center")
    fig.savefig("reshape2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------- 5. permute.png ----------
def fig_permute():
    fig, ax = new_ax(4.4, 2.4, (-0.5, 8.5), (-0.6, 2.6))

    def rbox(cx, cy):
        # white-filled and drawn on top, so leg ends running into the box are covered
        ax.add_patch(FancyBboxPatch((cx-0.6, cy-0.22), 1.2, 0.44,
                     boxstyle="round,pad=0.02,rounding_size=0.18",
                     fill=True, fc="white", lw=LW, ec="black", zorder=Z_NODE))

    cy = 0.4                  # box center y
    # legs are drawn down to the box center; the box (on top) covers the part inside it,
    # so each leg appears to meet the top edge of the box.

    # left: box with two up legs i, j
    lx = 0.9
    ax.plot([lx-0.3, lx-0.3], [cy, 1.4], color="black", lw=LW, zorder=Z_LINE)
    ax.plot([lx+0.3, lx+0.3], [cy, 1.4], color="black", lw=LW, zorder=Z_LINE)
    rbox(lx, cy)
    ax.text(lx-0.3, 1.6, "i", color=BLUE, fontsize=15, ha="center")
    ax.text(lx+0.3, 1.6, "j", color=BLUE, fontsize=15, ha="center")

    arrow(ax, 2.4, 3.6, 0.7)

    # right: box with crossed legs -> top labels j, i.
    # Each leg is three segments: vertical up from the box, a short crossing in the
    # middle, then vertical up again to the label. So the crossing is a small X sitting
    # between two parallel sections (top and bottom).
    rx = 5.6
    top = 1.6
    y_low, y_high = 1.0, 1.25   # the crossing happens between these heights
    # left leg: bottom at x=-0.3, crosses to x=+0.3, top at x=+0.3
    ax.plot([rx-0.3, rx-0.3, rx+0.3, rx+0.3], [cy, y_low, y_high, top],
            color="black", lw=LW, zorder=Z_LINE)
    # right leg: bottom at x=+0.3, crosses to x=-0.3, top at x=-0.3
    ax.plot([rx+0.3, rx+0.3, rx-0.3, rx-0.3], [cy, y_low, y_high, top],
            color="black", lw=LW, zorder=Z_LINE)
    rbox(rx, cy)
    ax.text(rx-0.3, top+0.2, "j", color=BLUE, fontsize=15, ha="center")
    ax.text(rx+0.3, top+0.2, "i", color=BLUE, fontsize=15, ha="center")
    fig.savefig("permute.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_tensors()
    fig_contraction()
    fig_reshape()
    fig_reshape2()
    fig_permute()
    print("done: tensors, tensor_contraction, reshape, reshape2, permute")
