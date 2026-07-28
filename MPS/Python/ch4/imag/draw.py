"""Draw the diagrams for Chapter 4 (Canonical form).

Run from inside ch4/imag/ :  python draw.py

Style (see ../../CLAUDE.md):
- Bonds/legs go to the node centre; the node is drawn on top (higher zorder), white-filled
  for open nodes so it covers the line end. Default font (mathtext), blue bonds/labels.
- Conventions for this chapter:
    open circle           = a generic MPS tensor (no orthogonality)
    left-pointing  triangle  ◁  = left-orthogonal  tensor (U,  U^dagger U = I)
    right-pointing triangle  ▷  = right-orthogonal tensor (V^dagger, V V^dagger = I)
    filled circle (orange)   = the orthogonality center
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

BLUE   = "#1f6fd6"
LBLUE  = "#7fbfe8"          # light blue fill for nodes (matches the reference)
ORANGE = "#f5b800"
LW = 1.8
Z_LINE = 1
Z_NODE = 3
R = 0.30


def new_ax(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect("equal"); ax.axis("off")
    return fig, ax

def bond(ax, x1, y1, x2, y2):
    ax.plot([x1, x2], [y1, y2], color=BLUE, lw=LW, zorder=Z_LINE)

def leg(ax, x1, y1, x2, y2):
    ax.plot([x1, x2], [y1, y2], color=BLUE, lw=LW, zorder=Z_LINE)

def circle(ax, x, y, r=R, fc=LBLUE, ec=BLUE, label=None, dy=-0.30):
    ax.add_patch(plt.Circle((x, y), r, fill=True, fc=fc, ec=ec, lw=LW, zorder=Z_NODE))
    if label:
        ax.text(x, y + dy - 0.16, label, fontsize=14, ha="center", va="top")

def tri(ax, x, y, kind, s=0.40, fc=LBLUE, ec=BLUE, label=None):
    """A triangle node, named by ORTHOGONALITY (it points toward the center):

      kind='left'  -> left-orthogonal  tensor, drawn point-RIGHT  (▷)
      kind='right' -> right-orthogonal tensor, drawn point-LEFT   (◁)
    """
    if kind == "left":           # left-orthogonal: apex on the right
        pts = [(x + s, y), (x - s, y + s), (x - s, y - s)]
    else:                        # right-orthogonal: apex on the left
        pts = [(x - s, y), (x + s, y + s), (x + s, y - s)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=LW, zorder=Z_NODE))
    if label:
        ax.text(x, y - s - 0.20, label, fontsize=14, ha="center", va="top")

def diamond(ax, x, y, s=0.34, fc=LBLUE, ec=BLUE, label=None):
    """A diamond node (used for the singular-value matrix S)."""
    pts = [(x, y + s), (x + s, y), (x, y - s), (x - s, y)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=LW, zorder=Z_NODE))
    if label:
        ax.text(x, y - s - 0.20, label, fontsize=14, ha="center", va="top")

def square(ax, x, y, s=0.30, fc="white", ec=BLUE, label=None):
    """A square node (used for a local operator)."""
    ax.add_patch(plt.Rectangle((x - s, y - s), 2 * s, 2 * s,
                 fill=True, fc=fc, ec=ec, lw=LW, zorder=Z_NODE))
    if label:
        ax.text(x, y, label, fontsize=13, ha="center", va="center")

def op_circle(ax, x, y, r=0.28, label=None):
    """A local operator: a circle in a distinct colour (orange), label centred."""
    ax.add_patch(plt.Circle((x, y), r, fill=True, fc=ORANGE, ec=ORANGE, lw=LW,
                 zorder=Z_NODE + 1))
    if label:
        ax.text(x, y, label, fontsize=13, ha="center", va="center", zorder=Z_NODE + 2)

def label_bond(ax, x, y, txt, dy=0.26):
    ax.text(x, y + dy, txt, fontsize=13, color=BLUE, ha="center")


# ---------------------------------------------------------------------------
def fig_gauge():
    """A A' = A G G^{-1} A'  (gauge freedom on a bond)."""
    fig, ax = new_ax(13.0, 2.8, (-0.6, 15.2), (-1.3, 1.7))
    y = 0.0
    LEG = 0.95

    # left side: A -- A'
    xs = [1.2, 2.9]
    bond(ax, xs[0] - 0.9, y, xs[0], y)
    bond(ax, xs[0], y, xs[1], y)
    bond(ax, xs[1], y, xs[1] + 0.9, y)
    for x, lab in zip(xs, ["$A$", "$A'$"]):
        leg(ax, x, y, x, y + LEG)
        circle(ax, x, y, label=lab)

    ax.text(5.0, y, "$=$", fontsize=20, ha="center", va="center")

    # right side: A -- G -- G^{-1} -- A'
    xs2 = [6.6, 8.3, 10.0, 11.7]
    bond(ax, xs2[0] - 0.9, y, xs2[0], y)
    for i in range(len(xs2) - 1):
        bond(ax, xs2[i], y, xs2[i + 1], y)
    bond(ax, xs2[-1], y, xs2[-1] + 0.9, y)
    leg(ax, xs2[0], y, xs2[0], y + LEG)
    leg(ax, xs2[3], y, xs2[3], y + LEG)
    circle(ax, xs2[0], y, label="$A$")
    circle(ax, xs2[1], y, fc=ORANGE, label="$G$")
    circle(ax, xs2[2], y, fc=ORANGE, label="$G^{-1}$")
    circle(ax, xs2[3], y, label="$A'$")

    fig.savefig("gauge.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_ortho():
    """Orthogonality conditions.

    Top:    U^dagger U = I  — two left-orthogonal triangles, contracted on the LEFT
            (physical leg + left bond), leaving the right bonds open  ==  identity.
    Bottom: V V^dagger = I  — two right-orthogonal triangles, contracted on the RIGHT,
            leaving the left bonds open  ==  identity (mirror image).
    """
    fig, ax = new_ax(9.5, 5.4, (-0.8, 9.8), (-3.0, 3.0))
    # shared horizontal geometry so both rows are exactly the same length
    xt   = 2.2          # triangle x
    xloop = 1.1         # x of the contraction loop's far edge
    xopen = xt + 1.1    # x where the open bonds end
    eqx  = 5.8
    xbrc = eqx + 1.45   # identity bracket CENTRE (shared by both rows -> vertically aligned)
    brl  = 0.55         # bracket arm length (total bracket width)

    def ident_open_right(yt, yb):   # ']' : spine on the left, arms to the right
        xs = xbrc - brl / 2
        bond(ax, xs, yt, xs, yb); bond(ax, xs, yt, xs + brl, yt); bond(ax, xs, yb, xs + brl, yb)
    def ident_open_left(yt, yb):    # '[' : spine on the right, arms to the left
        xs = xbrc + brl / 2
        bond(ax, xs, yt, xs, yb); bond(ax, xs, yt, xs - brl, yt); bond(ax, xs, yb, xs - brl, yb)

    # ---- top: U^dagger U = I  (contract on the LEFT, open on the RIGHT) ----
    yc = 1.6; yt, yb = yc + 0.8, yc - 0.8
    bond(ax, xt, yt, xt, yb)                                  # physical leg
    bond(ax, xt, yt, xloop, yt); bond(ax, xloop, yt, xloop, yb); bond(ax, xloop, yb, xt, yb)  # left loop
    bond(ax, xt, yt, xopen, yt); bond(ax, xt, yb, xopen, yb)  # right open bonds
    tri(ax, xt, yt, "left"); tri(ax, xt, yb, "left")          # left-orthogonal -> point right
    ax.text(xt, yt + 0.55, r"$U^\dagger$", fontsize=13, ha="center")
    ax.text(xt, yb - 0.55, "$U$", fontsize=13, ha="center")
    ax.text(eqx, yc, "$=$", fontsize=20, ha="center", va="center")
    ident_open_right(yt, yb)                                  # open legs on the right -> ']'

    # ---- bottom: V V^dagger = I  (contract on the RIGHT, open on the LEFT) ----
    yc = -1.6; yt, yb = yc + 0.8, yc - 0.8
    # mirror of the top about the vertical line x = (xloop + xopen)/2, so SAME width
    xmir = xloop + xopen                                      # reflection: x -> xmir - x
    xt_b = xmir - xt
    bond(ax, xt_b, yt, xt_b, yb)                              # physical leg
    bond(ax, xt_b, yt, xmir - xloop, yt); bond(ax, xmir - xloop, yt, xmir - xloop, yb); bond(ax, xmir - xloop, yb, xt_b, yb)  # right loop
    bond(ax, xt_b, yt, xmir - xopen, yt); bond(ax, xt_b, yb, xmir - xopen, yb)            # left open bonds
    tri(ax, xt_b, yt, "right"); tri(ax, xt_b, yb, "right")    # right-orthogonal -> point left
    ax.text(xt_b, yt + 0.55, r"$V^\dagger$", fontsize=13, ha="center")
    ax.text(xt_b, yb - 0.55, "$V$", fontsize=13, ha="center")
    ax.text(eqx, yc, "$=$", fontsize=20, ha="center", va="center")
    ident_open_left(yt, yb)                                   # open legs on the left -> '['

    fig.savefig("ortho.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_canonical():
    """Mixed canonical form: left-orthogonal ◁, center ●, right-orthogonal ▷."""
    fig, ax = new_ax(13.0, 2.6, (-0.6, 15.0), (-1.2, 1.6))
    y = 0.0
    LEG = 0.95
    xs = [1.2 + i * 1.9 for i in range(7)]
    oc = 3
    bond(ax, xs[0] - 0.9, y, xs[0], y)
    for i in range(len(xs) - 1):
        bond(ax, xs[i], y, xs[i + 1], y)
    bond(ax, xs[-1], y, xs[-1] + 0.9, y)
    for i, x in enumerate(xs):
        leg(ax, x, y, x, y + LEG)
        if i < oc:
            tri(ax, x, y, "left")
        elif i > oc:
            tri(ax, x, y, "right")
        else:
            circle(ax, x, y, fc=ORANGE)
    ax.text(xs[oc], y - 0.95, "orthogonality\ncenter", fontsize=11, color=ORANGE,
            ha="center", va="top")
    fig.savefig("canonical.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_qr_sweep():
    """Left-canonicalizing sweep: QR each site, push R into the neighbour, repeat."""
    fig, ax = new_ax(12.0, 6.0, (-0.6, 14.0), (-5.6, 1.6))
    LEG = 0.85
    xs = [1.2 + i * 1.7 for i in range(6)]

    def row(y, n_left):
        bond(ax, xs[0] - 0.8, y, xs[0], y)
        for i in range(len(xs) - 1):
            bond(ax, xs[i], y, xs[i + 1], y)
        bond(ax, xs[-1], y, xs[-1] + 0.8, y)
        for i, x in enumerate(xs):
            leg(ax, x, y, x, y + LEG)
            if i < n_left:
                tri(ax, x, y, "left")
            else:
                circle(ax, x, y)

    row(0.0, 0)       # all generic
    row(-1.9, 1)      # site 1 left-orthogonal
    row(-3.8, 2)      # sites 1-2 left-orthogonal
    # downward arrows between successive rows
    ax.annotate("", xy=(6.7, -0.95), xytext=(6.7, -0.30),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2))
    ax.annotate("", xy=(6.7, -2.85), xytext=(6.7, -2.20),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2))
    fig.savefig("qr_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_norm():
    """<psi|psi> for a canonical-form MPS, read left to right (three panels):

      (1) the two-row ladder (bra over ket), tensors in canonical form:
          left-orthogonal ▷, center ◆, right-orthogonal ◁.
      ( = )
      (2) the orthogonal tensors contract pairwise to identities (their rungs become
          plain wires), leaving only the two center diamonds.
      ( = )
      (3) the two center diamonds contracted = ||A_center||^2.
    """
    fig, ax = new_ax(15.0, 4.2, (-0.8, 22.5), (-2.4, 2.6))
    yt, yb = 1.0, -1.0
    oc = 3                      # center index among 0..6
    N = 7

    def node(x, y, i):
        if i < oc:
            tri(ax, x, y, "left")     # left-orthogonal ▷
        elif i > oc:
            tri(ax, x, y, "right")    # right-orthogonal ◁
        else:
            diamond(ax, x, y)         # center ◆

    # ---------- panel 1: full canonical ladder ----------
    xs = [1.0 + i * 1.4 for i in range(N)]
    for y in (yt, yb):
        bond(ax, xs[0] - 0.7, y, xs[-1] + 0.7, y)        # the horizontal rail
    bond(ax, xs[0] - 0.7, yt, xs[0] - 0.7, yb)           # close left dummy
    bond(ax, xs[-1] + 0.7, yt, xs[-1] + 0.7, yb)         # close right dummy
    for i, x in enumerate(xs):
        bond(ax, x, yt, x, yb)                            # vertical physical rung
        node(x, yt, i); node(x, yb, i)
    ax.text(xs[1], yt + 0.85, r"$\langle\psi|$", fontsize=14, ha="center", color=BLUE)
    ax.text(xs[1], yb - 0.95, r"$|\psi\rangle$", fontsize=14, ha="center", color=BLUE)

    ax.text(xs[-1] + 1.5, 0.0, "$=$", fontsize=22, ha="center", va="center")

    # ---------- panel 2: orthogonal tensors -> identity wires, only center left ----------
    x0 = xs[-1] + 2.6
    cx = x0 + 1.2                                          # center diamonds x
    # left identity loop (the collapsed left-orthogonal block): a wire that goes
    # along the top, closes on the far left, and returns along the bottom.
    bond(ax, x0, yt, cx, yt); bond(ax, x0, yb, cx, yb)
    bond(ax, x0, yt, x0, yb)
    # right identity loop
    bond(ax, cx, yt, x0 + 2.4, yt); bond(ax, cx, yb, x0 + 2.4, yb)
    bond(ax, x0 + 2.4, yt, x0 + 2.4, yb)
    # the two center diamonds, contracted on the physical rung
    bond(ax, cx, yt, cx, yb)
    diamond(ax, cx, yt); diamond(ax, cx, yb)

    ax.text(x0 + 3.1, 0.0, "$=$", fontsize=22, ha="center", va="center")

    # ---------- panel 3: the scalar ||A_center||^2 ----------
    ax.text(x0 + 4.7, 0.0, r"$\| A_{\mathrm{center}} \|^2$",
            fontsize=15, ha="center", va="center")

    fig.savefig("norm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_qr_svd():
    """How QR and SVD each produce orthogonal tensors from one tensor A.

    Top:    A = Q R          Q is left-orthogonal  (▷),  R is the remainder.
    Bottom: A = U S V^dagger U is left-orthogonal  (▷),  V^dagger right-orthogonal (◁),
                              S the singular values (diamond).
    Physical legs point up; bonds are horizontal.
    """
    fig, ax = new_ax(11.5, 5.0, (-0.8, 14.5), (-3.2, 2.0))
    LEG = 0.95

    def A_node(x, y):
        bond(ax, x - 0.9, y, x, y); bond(ax, x, y, x + 0.9, y)
        leg(ax, x, y, x, y + LEG)
        circle(ax, x, y, label="$A$")

    # ---- top: QR ----
    y = 0.7
    A_node(1.4, y)
    ax.text(3.4, y, "$=$", fontsize=20, ha="center", va="center")
    xQ, xR = 5.0, 7.0
    bond(ax, xQ - 0.9, y, xQ, y); bond(ax, xQ, y, xR, y); bond(ax, xR, y, xR + 0.9, y)
    leg(ax, xQ, y, xQ, y + LEG)
    tri(ax, xQ, y, "left", label="$Q$")          # left-orthogonal
    circle(ax, xR, y, label="$R$")
    ax.text(9.4, y, "(QR)", fontsize=13, ha="center", va="center", color=BLUE)

    # ---- bottom: SVD ----
    y = -1.7
    A_node(1.4, y)
    ax.text(3.4, y, "$=$", fontsize=20, ha="center", va="center")
    xU, xS, xV = 5.0, 7.0, 9.0
    bond(ax, xU - 0.9, y, xU, y); bond(ax, xU, y, xS, y); bond(ax, xS, y, xV, y)
    bond(ax, xV, y, xV + 0.9, y)
    leg(ax, xU, y, xU, y + LEG)
    tri(ax, xU, y, "left", label="$U$")          # left-orthogonal
    diamond(ax, xS, y, label="$S$")
    tri(ax, xV, y, "right", label=r"$V^\dagger$")  # right-orthogonal
    ax.text(11.4, y, "(SVD)", fontsize=13, ha="center", va="center", color=BLUE)

    fig.savefig("qr_svd.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_expectation():
    """<psi|O_c|psi> for a canonical-form MPS with the operator O on the center site,
    read left to right (two panels), mirroring norm.png:

      (1) the two-row ladder with a local operator (square) inserted on the center
          site's physical bond; tensors in canonical form (▷ ◆ ◁).
      ( = )
      (2) the orthogonal tensors collapse to identities, leaving only the two center
          diamonds with the operator between them:  ◆ - O - ◆.
    """
    fig, ax = new_ax(15.0, 4.6, (-0.8, 22.5), (-2.6, 2.8))
    yt, yb = 1.05, -1.05
    oc = 3
    N = 7

    def node(x, y, i):
        if i < oc:
            tri(ax, x, y, "left")
        elif i > oc:
            tri(ax, x, y, "right")
        else:
            diamond(ax, x, y)

    # ---------- panel 1: ladder with operator on the center physical bond ----------
    xs = [1.0 + i * 1.4 for i in range(N)]
    for y in (yt, yb):
        bond(ax, xs[0] - 0.7, y, xs[-1] + 0.7, y)
    bond(ax, xs[0] - 0.7, yt, xs[0] - 0.7, yb)
    bond(ax, xs[-1] + 0.7, yt, xs[-1] + 0.7, yb)
    for i, x in enumerate(xs):
        bond(ax, x, yt, x, yb)
        node(x, yt, i); node(x, yb, i)
    # operator square on the center vertical rung (drawn last, covers the bond)
    op_circle(ax, xs[oc], 0.0, label="$O$")
    ax.text(xs[1], yt + 0.9, r"$\langle\psi|$", fontsize=14, ha="center", color=BLUE)
    ax.text(xs[1], yb - 1.0, r"$|\psi\rangle$", fontsize=14, ha="center", color=BLUE)

    ax.text(xs[-1] + 1.5, 0.0, "$=$", fontsize=22, ha="center", va="center")

    # ---------- panel 2: collapsed to the center diamonds + operator ----------
    x0 = xs[-1] + 2.6
    cx = x0 + 1.2
    bond(ax, x0, yt, cx, yt); bond(ax, x0, yb, cx, yb); bond(ax, x0, yt, x0, yb)   # left loop
    bond(ax, cx, yt, x0 + 2.4, yt); bond(ax, cx, yb, x0 + 2.4, yb)
    bond(ax, x0 + 2.4, yt, x0 + 2.4, yb)                                            # right loop
    bond(ax, cx, yt, cx, yb)                                                        # center rung
    diamond(ax, cx, yt); diamond(ax, cx, yb)
    op_circle(ax, cx, 0.0, label="$O$")                                            # operator

    fig.savefig("expectation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_gauge()
    fig_ortho()
    fig_canonical()
    fig_qr_svd()
    fig_qr_sweep()
    fig_norm()
    fig_expectation()
    print("done: gauge, ortho, qr_svd, canonical, qr_sweep, norm, expectation")
