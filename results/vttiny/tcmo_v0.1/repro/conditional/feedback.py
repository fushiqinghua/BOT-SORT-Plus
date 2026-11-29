"""Keep the M5 output and gate its effect on the formal track state."""

from copy import copy
from inspect import getclosurevars, getsource, getsourcefile
from textwrap import dedent

import numpy as np

from assets import RULES, require


POLICIES = ("always", "never", "conditional")
FEEDBACK_RULE = dict(min_quality=.80, min_geometry_iou=.60)


def vote(quality, selected_iou, anchor_iou, policy):
    """Use only the already-selected candidate and causal R1 geometry."""
    geometry = min(selected_iou, anchor_iou)
    return policy == "always" or (policy == "conditional" and
           quality >= FEEDBACK_RULE["min_quality"] and geometry >= FEEDBACK_RULE["min_geometry_iou"])


def make_conditional_loop(base, policy):
    from capture import replace_once
    from tcmo_online import FrameTransaction

    require(policy in POLICIES, "Unknown feedback policy")

    class SplitTransaction(FrameTransaction):
        def weak(self, proposed, all_dets):
            result = super().weak(proposed, all_dets)
            # Both previews start at the same native/W0 boundary. Lists and
            # accepted-ID sets are private to each branch of the transaction.
            self.formal = copy(self)
            self.formal.replacements = self.replacements.copy()
            self.formal.discarded = self.discarded.copy()
            return result

    # Reuse the frozen R2 association and per-frame ownership ordering.
    finalize = base._combined_finalize
    source = replace_once(dedent(getsource(finalize)), "transaction = FrameTransaction(",
                          "transaction = SplitTransaction(")
    source = replace_once(source, """    transaction.commit(after_w if emit else transaction.preview)
    if emit:
        self._canonical,self._emission=base,transaction.output
    return (base if emit else transaction.output),weak,rejected""",
                          """    transaction.commit(transaction.formal.preview)
    self._canonical = transaction.formal.output
    self._emission = transaction.output
    return self._canonical, weak, rejected""")
    scope = dict(finalize.__globals__, **getclosurevars(finalize).nonlocals)
    scope["SplitTransaction"] = SplitTransaction
    exec(compile(source, getsourcefile(finalize), "exec"), scope)

    class ConditionalLoop(base):
        _combined_finalize = scope[finalize.__name__]

        def _trial_r2(self, transaction, choice):
            previous = len(self.tcmo_events)
            super()._trial_r2(transaction, choice)
            if len(self.tcmo_events) == previous:
                return
            event = self.tcmo_events[-1]
            if event["event"] != "emitted_only":
                return
            tid, modality = event["track_id"], event["source_key"][2]
            requested = vote(event["q"], event["selected_iou"], event["anchor_iou"], policy)
            if requested and transaction.formal.offer(transaction.replacements[-1]) is not None:
                anchor = self.anchors[tid]
                require(anchor.ready and not anchor.spent, "Auxiliary state wrote past the episode budget")
                anchor.spent = True
                self.committed_ids.add(tid)
                self.tcmo_counts["emitted_only_" + modality] -= 1
                self.tcmo_counts["committed_" + modality] += 1
                event.update(event="committed", state_committed=True, spent_after=True)
            decision = "write" if event["state_committed"] else "formal_reject" if requested else "emit_only"
            event["feedback_decision"] = decision
            self.tcmo_counts["feedback_" + decision] += 1

        def publish(self, formal):
            require(not self._published and np.array_equal(formal, self._canonical),
                    "Formal output changed before publishing auxiliary boxes")
            self._published = True
            rows = {int(row[4]): row for row in self._emission}
            only = {e["track_id"] for e in self.tcmo_events if e["event"] == "emitted_only"}
            require(len(rows) == len(self._emission) == len(formal) + len(only) and
                    set(rows) - {int(row[4]) for row in formal} == only and
                    all(np.array_equal(row, rows.get(int(row[4]))) for row in formal) and
                    {tid for tid, row in rows.items() if row[7] == RULES["auxiliary_det_ind"]} ==
                    only | self.committed_ids, "Output-only publication changed a formal row or source")
            return self._emission

    return ConditionalLoop
