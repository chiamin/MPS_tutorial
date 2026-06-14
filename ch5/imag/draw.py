"""Draw the diagrams for Chapter 5 (Entanglement & bond dimension).

Run from inside ch5/imag/ :  python draw.py

Style (see ../../CLAUDE.md), kept consistent with ch1-ch4:
- Bonds/legs go to the node centre; the node is drawn on top (higher zorder), white-filled
  for open nodes so it covers the line end. Default font (mathtext), blue bonds/labels.
- Tensor-node conventions reused from ch4:
    open circle              = a generic MPS tensor (no orthogonality)
    left-pointing  triangle  (apex right) = left-orthogonal  tensor (U,  U^dag U = I)
    right-pointing triangle  (apex left)  = right-orthogonal tensor (V^dag, V V^dag = I)
    filled circle (orange)   = the orthogonality center
    diamond                  = the singular-value matrix S / the diagonal spectrum
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

BLUE   = "#1f6fd6"
LBLUE  = "#7fbfe8"
ORANGE = "#f5b800"
GREY   = "#9aa0a6"
LW = 1.8
Z_LINE = 1
Z_NODE = 3
R = 0.30


def new_ax(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect("equal"); ax.axis("off")
    return fig, ax

def bond(ax, x1, y1, x2, y2, color=BLUE):
    ax.plot([x1, x2], [y1, y2], color=color, lw=LW, zorder=Z_LINE)

def leg(ax, x1, y1, x2, y2, color=BLUE):
    ax.plot([x1, x2], [y1, y2], color=color, lw=LW, zorder=Z_LINE)

def circle(ax, x, y, r=R, fc=LBLUE, ec=BLUE, label=None, dy=-0.30):
    ax.add_patch(plt.Circle((x, y), r, fill=True, fc=fc, ec=ec, lw=LW, zorder=Z_NODE))
    if label:
        ax.text(x, y + dy - 0.16, label, fontsize=14, ha="center", va="top")

def tri(ax, x, y, kind, s=0.40, fc=LBLUE, ec=BLUE, label=None, dy=-0.20):
    """Triangle node named by ORTHOGONALITY (points toward the center):
      kind='left'  -> left-orthogonal  tensor, drawn apex-RIGHT
      kind='right' -> right-orthogonal tensor, drawn apex-LEFT
    """
    if kind == "left":
        pts = [(x + s, y), (x - s, y + s), (x - s, y - s)]
    else:
        pts = [(x - s, y), (x + s, y + s), (x + s, y - s)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=LW, zorder=Z_NODE))
    if label:
        ax.text(x, y - s + dy, label, fontsize=14, ha="center", va="top")

def diamond(ax, x, y, s=0.34, fc=ORANGE, ec=BLUE, label=None, dy=-0.20):
    pts = [(x, y + s), (x + s, y), (x, y - s), (x - s, y)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=LW, zorder=Z_NODE))
    if label:
        ax.text(x, y - s + dy, label, fontsize=14, ha="center", va="top")

def label_bond(ax, x, y, txt, dy=0.26, color=BLUE):
    ax.text(x, y + dy, txt, fontsize=13, color=color, ha="center")


# ---------------------------------------------------------------------------
def fig_schmidt():
    """Schmidt decomposition: a state |psi> as one big tensor, split by an SVD on the
    (A | B) bipartition into  U  S  V^dagger, i.e. sum_i xi_i |i>_A |i>_B.

    Top:    one fat node |psi> with an A-bundle of legs (left) and a B-bundle (right).
    Bottom: U (left-orthogonal) -- S (diamond) -- V^dagger (right-orthogonal),
            joined by the Schmidt bond of dimension = #(singular values).
    """
    fig, ax = new_ax(11.5, 5.2, (-0.8, 13.8), (-3.4, 2.4))
    LEGUP = 1.05

    def fan(ax, x, y, x_targets):
        """Draw legs from node (x,y) fanning UP to a row of target x's at y+LEGUP."""
        for xt in x_targets:
            ax.plot([x, xt], [y, y + LEGUP], color=BLUE, lw=LW, zorder=Z_LINE)

    # ---- top: the full state as one fat tensor, A legs left, B legs right ----
    y = 0.7
    xp = 2.4
    A_targets = [xp - 1.55, xp - 1.05, xp - 0.55]      # 3 A legs, evenly fanned left
    B_targets = [xp + 0.55, xp + 1.05, xp + 1.55]      # 3 B legs, evenly fanned right
    fan(ax, xp, y, A_targets + B_targets)
    circle(ax, xp, y, r=0.5, label=r"$|\psi\rangle$", dy=-0.5)
    ax.text(A_targets[0] - 0.05, y + LEGUP + 0.16, "A", fontsize=14, color=BLUE, ha="center")
    ax.text(B_targets[-1] + 0.05, y + LEGUP + 0.16, "B", fontsize=14, color=BLUE, ha="center")

    ax.text(5.7, y, "$=$", fontsize=22, ha="center", va="center")

    # ---- right of the equals: U -- S -- V^dag ----
    xU, xS, xV = 7.5, 9.4, 11.3
    bond(ax, xU, y, xS, y); bond(ax, xS, y, xV, y)
    fan(ax, xU, y, [xU - 0.5, xU, xU + 0.5])           # A legs up from U
    fan(ax, xV, y, [xV - 0.5, xV, xV + 0.5])           # B legs up from V^dag
    tri(ax, xU, y, "left",  label="$U$")
    diamond(ax, xS, y, label="$S$")
    tri(ax, xV, y, "right", label=r"$V^\dagger$")
    label_bond(ax, (xU + xS) / 2, y, r"$\xi_i$", dy=0.32)
    ax.text(xU, y + LEGUP + 0.16, "A", fontsize=13, color=BLUE, ha="center")
    ax.text(xV, y + LEGUP + 0.16, "B", fontsize=13, color=BLUE, ha="center")

    # ---- the Schmidt-sum formula underneath ----
    ax.text(6.4, -2.5,
            r"$|\psi\rangle = \sum_i \xi_i\, |i\rangle_A\, |i\rangle_B$",
            fontsize=17, ha="center", va="center")

    fig.savefig("schmidt.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_partial_trace():
    """rho_A = Tr_B |psi><psi| as a three-term equation, for a 4-site MPS in mixed canonical
    form with the center on the bond between A = {1,2} and B = {3,4}.

        rho_A  =  [diagram 1]  =  [diagram 2]  =  sum_i lambda_i |i>_A <i|_A

    diagram 1: two rows (bra above, ket below). A sites = left-orthogonal (apex-right) with
               open physical legs; the center-bond S diamond in each row; B sites =
               right-orthogonal, traced out (bra/ket physical legs joined). NO dummy bonds
               drawn at the far left/right ends.
    diagram 2: the B block has been contracted to the identity, so only the A side and the
               two center-bond S diamonds remain. The two S diamonds (one per row) are boxed
               together as Lambda = S^2, labelled lambda_i = xi_i^2.
    """
    fig, ax = new_ax(15.5, 4.4, (-0.3, 20.4), (-2.6, 2.6))
    yt, yb = 1.0, -1.0
    LEGUP = 0.9

    def Atri(x, kind):
        """A pair of A-side triangles (bra row + ket row) with open physical legs."""
        leg(ax, x, yt, x, yt + LEGUP); leg(ax, x, yb, x, yb - LEGUP)
        tri(ax, x, yt, kind, s=0.28); tri(ax, x, yb, kind, s=0.28)

    def Sdia(x, s=0.24):
        diamond(ax, x, yt, s=s, label=None); diamond(ax, x, yb, s=s, label=None)

    def dbox(x0, x1, label, pad=0.42):
        """Dashed box around the BOTTOM-row (ket) triangles over [x0,x1], labelled below."""
        ax.add_patch(plt.Rectangle((x0, yb - pad), x1 - x0, 2 * pad, fill=False,
                                   ec="black", lw=1.4, ls="--", zorder=Z_NODE + 1))
        ax.text((x0 + x1) / 2, yb - 1.18, label, fontsize=14, color="black",
                ha="center", va="top")

    # =====================================================================
    # "rho_A ="
    ax.text(0.2, 0.0, r"$\rho_A$", fontsize=17, ha="left", va="center")
    ax.text(1.5, 0.0, "$=$", fontsize=20, ha="center", va="center")

    # ---- diagram 1: full canonical MPS sandwich, no dummy end bonds ----
    a1, a2 = 2.6, 4.0                     # A sites
    xS1 = 5.0                             # center-bond S
    b1, b2 = 6.0, 7.4                     # B sites (traced)
    for y in (yt, yb):                    # horizontal bonds (NO closing dummy verticals)
        bond(ax, a1, y, a2, y); bond(ax, a2, y, xS1, y); bond(ax, xS1, y, b1, y)
        bond(ax, b1, y, b2, y)
    Atri(a1, "left"); Atri(a2, "left")
    Sdia(xS1)
    ax.text(xS1, yb - 0.42, r"$\xi_i$", fontsize=13, color=BLUE, ha="center", va="top")
    for x in (b1, b2):                    # B traced: join bra & ket physical legs
        bond(ax, x, yt, x, yb)
        tri(ax, x, yt, "right", s=0.28); tri(ax, x, yb, "right", s=0.28)
    # close the B block on the far right (the trace over the last B bond)
    bond(ax, b2, yt, b2 + 0.55, yt); bond(ax, b2, yb, b2 + 0.55, yb)
    bond(ax, b2 + 0.55, yt, b2 + 0.55, yb)
    # boxes: A -> |i>_A, B -> |i>_B
    dbox(a1 - 0.5, a2 + 0.5, r"$|i\rangle_A$")
    dbox(b1 - 0.5, b2 + 0.5, r"$|i\rangle_B$")

    ax.text(8.7, 0.0, "$=$", fontsize=20, ha="center", va="center")

    # ---- diagram 2: B contracted to identity; A side + boxed Lambda ----
    c1, c2 = 9.8, 11.2                    # A sites
    xS2 = 12.2                            # the two merged S diamonds -> Lambda
    xclose = xS2 + 1.0                    # where the A-right bond closes (B -> identity)
    for y in (yt, yb):
        bond(ax, c1, y, c2, y); bond(ax, c2, y, xS2, y)
        bond(ax, xS2, y, xclose, y)      # A-right bond, now contracted with itself
    bond(ax, xclose, yt, xclose, yb)     # the identity from tracing out B closes this bond
    Atri(c1, "left"); Atri(c2, "left")
    Sdia(xS2)
    # box the A side -> |i>_A
    dbox(c1 - 0.5, c2 + 0.5, r"$|i\rangle_A$")
    # box the two S diamonds together as Lambda = S^2, labelled lambda_i = xi_i^2
    ax.add_patch(plt.Rectangle((xS2 - 0.42, yb - 0.42), 0.84, (yt - yb) + 0.84, fill=False,
                               ec="black", lw=1.4, ls="--", zorder=Z_NODE + 1))
    ax.text(xS2, yb - 0.62, r"$\lambda_i = \xi_i^2$", fontsize=13, color="black",
            ha="center", va="top")

    ax.text(15.0, 0.0, "$=$", fontsize=20, ha="center", va="center")

    # ---- closed form ----
    ax.text(17.6, 0.0, r"$\sum_i \lambda_i\, |i\rangle_A\langle i|_A$",
            fontsize=17, ha="center", va="center")

    fig.savefig("partial_trace.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_schmidt()
    fig_partial_trace()
    print("done: schmidt, partial_trace")
