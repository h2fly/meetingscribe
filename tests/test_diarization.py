"""Speaker-label prompt contract.

The diarization itself (cam++ voice prints, whole-meeting clustering) runs on
the SenseVoice path and is covered in tests/test_local_stt.py. FunASR's own
diarization (`_spk_lines`, the single-pass gate) was removed with FunASR in
1.0.3.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import meetingscribe as ms


# ── prompt contract ───────────────────────────────────────────────────────────

def test_polish_prompt_tells_llm_to_keep_speaker_labels():
    """The polish step strips timestamps; it must NOT strip speaker labels,
    or diarization would be lost before the notes prompt ever sees it."""
    prompt = ms._resolve_prompt(ms.load_config(), "polish")
    assert "[说话人N]" in prompt
    assert "不要把不同 N 合并成一个人" in prompt
