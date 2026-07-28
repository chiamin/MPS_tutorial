"""Draw the diagrams for Chapter 3 (Tensor -> MPS).

Run from inside ch3/imag/ :  python draw.py

The figure is pure diagram (no text explanations, no blue arrows). The step-by-step
explanation lives in the notebook markdown. The starting tensor uses a long (bar-shaped)
node so all its physical legs attach cleanly.

Rules (see ../../CLAUDE.md):
- Bonds/legs connect to the node center; the node is drawn on top (higher zorder) with a
  white fill, so it covers the line end and the bond appears to meet the node edge.
- Style: open (white-filled) black nodes, black legs; default font.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BLUE = "#1f6fd6"
LW = 1.8
Z_LINE = 1
Z_NODE = 3
R = 0.30


def new_ax(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect("equal"); ax.axis("off")
    return fig, ax

def circle(ax, x, y, filled=False, r=R, label=None):
    if filled:
        kw = dict(fill=True, fc=BLUE, ec=BLUE, lw=LW, zorder=Z_NODE)
    else:
        kw = dict(fill=True, fc="white", ec="black", lw=LW, zorder=Z_NODE)
    ax.add_patch(plt.Circle((x, y), r, **kw))
    if label:
        ax.text(x, y - r - 0.34, label, fontsize=15, ha="center", va="top")

def bar(ax, x, y, half_w, half_h=0.30, filled=True, label=None):
    """A long (bar-shaped) node, so several legs attach along its top edge."""
    fc = BLUE if filled else "white"
    ec = BLUE if filled else "black"
    ax.add_patch(FancyBboxPatch((x - half_w, y - half_h), 2 * half_w, 2 * half_h,
                 boxstyle="round,pad=0.02,rounding_size=0.12",
                 fill=True, fc=fc, ec=ec, lw=LW, zorder=Z_NODE))
    if label:
        ax.text(x, y - half_h - 0.34, label, fontsize=15, ha="center", va="top")

def line(ax, x1, y1, x2, y2):
    ax.plot([x1, x2], [y1, y2], color="black", lw=LW, zorder=Z_LINE)


def fig_steps():
    fig, ax = new_ax(7.5, 11.0, (-0.5, 9.5), (-0.5, 19.0))
    DX = 4.6

    # ============ Step 1: tensor T (bar node, 4 physical legs) ============
    y = 17.2
    bw = 1.5
    for k in range(4):
        xx = DX + (k - 1.5) * (2 * bw / 3)      # 4 legs spread along the bar top
        line(ax, xx, y, xx, y + 0.95)
    bar(ax, DX, y, half_w=bw, filled=True, label="$T$")

    # ============ Step 2: reshape into a matrix M ============
    y = 13.4
    line(ax, DX, y, DX, y + 0.95)               # row leg (d)
    line(ax, DX, y, DX + 1.9, y)                # column leg (d^3)
    circle(ax, DX, y, filled=True, r=0.34, label="$M$")

    # ============ Step 3: SVD  M = U S V^dagger ============
    y = 9.6
    xU, xS, xV = DX - 1.8, DX, DX + 1.8
    line(ax, xU, y, xU, y + 0.95)
    line(ax, xU, y, xS, y)
    line(ax, xS, y, xV, y)
    line(ax, xV, y, xV + 1.7, y)
    circle(ax, xU, y, filled=False, label="$U$")
    circle(ax, xS, y, filled=True, r=0.22, label="$S$")
    circle(ax, xV, y, filled=True, label=r"$V^\dagger$")

    # ============ Step 4: A (kept) -- bond -- S V^dagger (carries on) ============
    y = 5.6
    xA, xR = DX - 1.7, DX + 1.7
    line(ax, xA, y, xA, y + 0.95)
    line(ax, xA, y, xR, y)
    line(ax, xR, y, xR, y + 0.95)
    line(ax, xR, y, xR + 1.7, y)
    circle(ax, xA, y, filled=False, label="$A$")
    circle(ax, xR, y, filled=True, r=0.34, label=r"$S V^\dagger$")

    fig.savefig("tensor_to_mps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def bond_blue(ax, x1, y1, x2, y2):
    """A virtual bond, drawn in blue (center to center; nodes cover the ends)."""
    ax.plot([x1, x2], [y1, y2], color=BLUE, lw=LW, zorder=Z_LINE)


def fig_mps4():
    """Left: a 4-index tensor T. Arrow. Right: the equivalent 4-site MPS with blue
    virtual bonds. Physical indices s_1..s_4 label the legs on both sides; bond indices
    a_1..a_3 label the MPS bonds."""
    fig, ax = new_ax(12.0, 3.2, (-0.5, 15.5), (-1.3, 2.4))
    y = 0.0

    # ---- left: the single 4-index tensor T (wide bar node, black/open) ----
    # Legs are drawn from the bar center upward; the bar (on top) covers the part inside
    # it, so the legs are not joined right at the edge but emerge from within the node.
    tx, bw = 1.9, 1.9
    leg_step = 1.0                      # keep all 4 legs inside the bar (max offset 1.5*step)
    for k in range(4):
        xx = tx + (k - 1.5) * leg_step
        line(ax, xx, y, xx, y + 1.1)
        ax.text(xx, y + 1.36, f"$s_{k+1}$", fontsize=15, ha="center")
    bar(ax, tx, y, half_w=bw, filled=False, label="$T$")

    # ---- arrow (short, centered between the two figures: gap is ~3.8..7.4) ----
    mid = 5.6
    ax.annotate("", xy=(mid + 0.45, y), xytext=(mid - 0.45, y),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2.4))

    # ---- right: the 4-site MPS ----
    xs = [7.6, 9.6, 11.6, 13.6]
    for i in range(3):
        bond_blue(ax, xs[i], y, xs[i + 1], y)
        ax.text((xs[i] + xs[i + 1]) / 2, y + 0.30, f"$a_{i+1}$",
                fontsize=15, color=BLUE, ha="center")
    for i, x in enumerate(xs):
        line(ax, x, y, x, y + 0.95)
        ax.text(x, y + 1.22, f"$s_{i+1}$", fontsize=15, ha="center")
    for x in xs:
        circle(ax, x, y, filled=False)

    fig.savefig("mps_4site.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_svd_split():
    """What `svd_split` does, on a 4-leg tensor, read left to right (three panels):

      (input)   one node, 4 physical legs up; leg 1 = 'row', legs 2-4 braced as 'column'.
      ( = )     SVD:  U --x-- S --x-- V^dagger  (physical legs up, virtual bonds horizontal).
      (arrow)   absorb S into V^dagger  ->  U --x-- (S V^dagger).

    MPS convention throughout: physical legs point UP, virtual bonds are horizontal.
    """
    import numpy as np

    fig, ax = new_ax(16.5, 4.4, (-0.5, 24.0), (-1.6, 3.6))
    y = 0.0
    LEGUP = 1.05
    STEP = 0.92                      # spacing between physical legs

    def phys_legs(x_center, n):
        """Draw n physical legs pointing up, centred on x_center; return their x's."""
        x0 = x_center - (n - 1) * STEP / 2
        xs = [x0 + k * STEP for k in range(n)]
        for xx in xs:
            line(ax, xx, y, xx, y + LEGUP)
        return xs

    def brace_top(x1, x2, yb, label):
        """A smooth curly brace over the legs (opening downward, label above).

        Uses the standard half-cosine brace profile: it rises from each end, dips to
        a sharp central tip, giving the familiar '}'-on-its-side shape.
        """
        n = 100
        xx = np.linspace(x1, x2, n)
        s = np.linspace(0, 1, n)
        h = 0.26                                  # overall brace height
        # half-cosine bumps on each side + a central spike (classic brace curve)
        prof = (np.sin(np.pi * s) ** 0.6)         # rounded shoulders, 0 at the ends
        prof = prof * (1 - 0.55 * np.abs(np.sin(2 * np.pi * s)))  # pinch the centre
        yy = yb + h * prof
        # central tip
        xm = (x1 + x2) / 2
        ax.plot(xx, yy, color=BLUE, lw=1.5, zorder=Z_LINE)
        ax.plot([xm, xm], [yb + h * prof[n // 2], yb + h + 0.04],
                color=BLUE, lw=1.5, zorder=Z_LINE)
        ax.text(xm, yb + h + 0.14, label, fontsize=13, color=BLUE, ha="center",
                va="bottom")

    YLAB = y + LEGUP + 0.10          # height of the brace / row label

    # ---- (1) input tensor T: leg1 = row, legs 2-4 braced 'column' ----
    cx = 2.6
    xs = phys_legs(cx, 4)
    ax.text(xs[0], YLAB + 0.30, "row", fontsize=13, color=BLUE, ha="center", va="bottom")
    brace_top(xs[1], xs[3], YLAB, "column")
    bar(ax, cx, y, half_w=1.95, filled=True, label="$T$")

    ax.text(6.0, y, "$=$", fontsize=22, ha="center", va="center")

    # ---- (2) SVD: U --x-- S --x-- V^dagger ----
    # U carries the 'row' leg; V^dagger is a bar node carrying the 3 'column' legs.
    xU = 7.4
    xV = 11.2                          # centre of the V^dagger bar block
    V_half = 1.45
    xVedge = xV - V_half               # left edge of the V^dagger bar
    xS = (xU + xVedge) / 2             # S sits at the MIDDLE of the U..V^dagger bond
    line(ax, xU, y, xU, y + LEGUP)
    ax.text(xU, YLAB + 0.30, "row", fontsize=13, color=BLUE, ha="center", va="bottom")
    bond_blue(ax, xU, y, xS, y)
    bond_blue(ax, xS, y, xVedge, y)
    ax.text((xU + xS) / 2, y + 0.30, "$D$", fontsize=14, color=BLUE, ha="center")
    ax.text((xS + xVedge) / 2, y + 0.30, "$D$", fontsize=14, color=BLUE, ha="center")
    xsV = phys_legs(xV, 3)
    brace_top(xsV[0], xsV[2], YLAB, "column")
    circle(ax, xU, y, filled=False, label="$U$")
    circle(ax, xS, y, filled=True, r=0.22, label="$S$")
    bar(ax, xV, y, half_w=V_half, filled=True, label=r"$V^\dagger$")

    # ---- arrow: absorb S into V^dagger ----
    mid = 14.6
    ax.annotate("", xy=(mid + 0.6, y), xytext=(mid - 0.6, y),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.2))
    ax.text(mid, y + 0.45, "absorb $S$", fontsize=12, color=BLUE, ha="center")

    # ---- (3) U --x-- (S V^dagger) ----
    xU2 = 16.2
    line(ax, xU2, y, xU2, y + LEGUP)
    ax.text(xU2, YLAB + 0.30, "row", fontsize=13, color=BLUE, ha="center", va="bottom")
    sv_center = 19.8
    bond_blue(ax, xU2, y, sv_center - 1.45, y)
    ax.text((xU2 + sv_center - 1.45) / 2, y + 0.30, "$D$", fontsize=14, color=BLUE,
            ha="center")
    xs3 = phys_legs(sv_center, 3)
    brace_top(xs3[0], xs3[2], YLAB, "column")
    circle(ax, xU2, y, filled=False, label="$U$")
    bar(ax, sv_center, y, half_w=1.45, filled=True, label=r"$S V^\dagger$")

    fig.savefig("svd_split.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_zip_step(k, fname):
    """Cumulative zipper state after splitting site k (1-based) of a 4-site MPS.

    Sites 1..k are fixed (open circles, physical leg up, horizontal bonds labelled
    with concrete dimensions); the remaining block M is a filled bar carrying the
    remaining physical legs plus the trailing right dummy bond.

    Bond dimensions along the chain: [1, 2, 4, 2, 1].
    """
    N = 4
    bonds = [1, 2, 4, 2, 1]            # left-to-right bond dims (len N+1)
    d = 2
    y = 0.0
    LEGUP = 1.0
    XSTEP = 1.7                        # horizontal spacing between fixed sites

    fig, ax = new_ax(13.5, 3.2, (-1.0, 21.0), (-1.4, 2.2))

    def dummy_stub(x, side):
        """A short bond stub for a dimension-1 dummy bond at the far end, labelled '1'."""
        dx = -0.95 if side == "left" else 0.95
        bond_blue(ax, x, y, x + dx, y)
        ax.text(x + dx, y + 0.26, "1", fontsize=13, color=BLUE, ha="center")

    # ---- fixed sites 1..k (open circles) ----
    xs = [1.2 + i * XSTEP for i in range(k)]
    # left dummy stub on site 1
    dummy_stub(xs[0], "left")
    for i in range(k):
        x = xs[i]
        line(ax, x, y, x, y + LEGUP)                         # physical leg up
        ax.text(x, y + LEGUP + 0.26, f"${d}$", fontsize=13, ha="center")
        if i + 1 < k:                                        # bond to next fixed site
            bond_blue(ax, x, y, xs[i + 1], y)
            ax.text((x + xs[i + 1]) / 2, y + 0.26, f"${bonds[i+1]}$",
                    fontsize=13, color=BLUE, ha="center")
        circle(ax, x, y, filled=False, label=f"$A_{i+1}$")

    if k == N:
        # last step: nothing remains -- the chain is the full MPS.
        dummy_stub(xs[-1], "right")        # closing right dummy on the last site
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    # ---- remaining block M (filled bar) ----
    n_rest = N - k                     # physical legs still inside M
    x_last = xs[-1]
    left_bond = bonds[k]               # left bond of M = right bond of site k
    bar_half = 0.55 + 0.42 * (n_rest - 1)
    xM = x_last + 1.9 + bar_half       # centre of the M bar
    bond_blue(ax, x_last, y, xM - bar_half, y)
    ax.text((x_last + xM - bar_half) / 2, y + 0.26, f"${left_bond}$",
            fontsize=13, color=BLUE, ha="center")
    # physical legs of M, spread along the bar
    x0 = xM - (n_rest - 1) * 0.85 / 2
    for j in range(n_rest):
        xx = x0 + j * 0.85
        line(ax, xx, y, xx, y + LEGUP)
        ax.text(xx, y + LEGUP + 0.26, f"${d}$", fontsize=13, ha="center")
    bar(ax, xM, y, half_w=bar_half, filled=True, label="$M$")
    dummy_stub(xM + bar_half, "right")   # trailing right dummy

    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_steps()
    fig_mps4()
    fig_svd_split()
    for k in range(1, 5):
        fig_zip_step(k, f"step{k}.png")
    print("done: tensor_to_mps, mps_4site, svd_split, step1-4")
