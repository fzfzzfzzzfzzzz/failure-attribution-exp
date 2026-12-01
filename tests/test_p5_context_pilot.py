from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from p5_context_pilot import clip, expand_candidates
from p5_graph import Step


def test_longer_candidate_excerpt_preserves_request_and_other_evidence():
    class Encoder:
        ids = staticmethod(list)
        text = staticmethod("".join)

        @staticmethod
        def count_request(request):
            return len(request["state"])

    encoder = Encoder()
    text = "H" * 250 + "Middle evidence" + "T" * 250
    old = clip(text, encoder.ids(text), 420, encoder)
    req = {"state": f"Task\n\ns0001 | Agent owner\n{old}\n\ns0002 | Agent peer\nOther evidence",
           "questions": {"decisive_step": {"criteria": {"s0001": "owner", "s0002": "peer"}}}}
    expanded, detail = expand_candidates(req, [Step("s0001", "owner", "message", text),
                                                Step("s0002", "peer", "message", "Other evidence")],
                                         ["s0001", "s0002"], None, encoder)
    assert expanded["questions"] == req["questions"]
    assert expanded["state"] == req["state"].replace(old, text)
    assert detail["candidates"]["s0001"]["full"]
