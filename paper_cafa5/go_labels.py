"""Display names for the three GO sub-ontologies: BP, MF and CC, as in GO usage.

The data keep the CAFA5 names (BPO, MFO, CCO, e.g. the cell "NK BPO"); figures and tables show BP, MF and CC.
"""

from __future__ import annotations

import re

_PAT = re.compile(r"\b(BP|MF|CC)O\b")


def relabel_text(s: str) -> str:
    """'NK BPO' -> 'NK BP'; leaves everything else unchanged."""
    return _PAT.sub(r"\1", s)


def relabel_lines(lines: list[str]) -> list[str]:
    return [relabel_text(s) for s in lines]


def relabel_fig(fig) -> None:
    """Rename BPO/MFO/CCO in every text of a matplotlib figure (titles, labels, ticks, legends, annotations)."""
    import matplotlib.text as mtext

    fig.canvas.draw()  # tick labels exist only after a draw
    for ax in fig.axes:
        for axis, set_ticks, get_lim, set_lim in ((ax.xaxis, ax.set_xticks, ax.get_xlim, ax.set_xlim),
                                                  (ax.yaxis, ax.set_yticks, ax.get_ylim, ax.set_ylim)):  # fmt: skip
            labels = [t.get_text() for t in axis.get_ticklabels()]
            if any(_PAT.search(s) for s in labels):
                lim = get_lim()
                set_ticks(axis.get_ticklocs(), [relabel_text(s) for s in labels])
                set_lim(lim)
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if _PAT.search(s):
            t.set_text(relabel_text(s))
