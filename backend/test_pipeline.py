"""Policy unit tests use fixtures only. No synthetic CUDA inference."""

from types import SimpleNamespace
import pytest
from .app.services import (
    pipeline_selector as selector,
    gpu_manager as gpu,
    fgt_service as fgt,
)


def hardware(free=29):
    return dict(
        name="RTX 5090",
        manufacturer="NVIDIA",
        cuda=True,
        compatible=True,
        total=32,
        free=free,
        reason="",
    )


def test_routing(monkeypatch, tmp_path):
    monkeypatch.setattr(fgt, "REPO", tmp_path)
    monkeypatch.setattr(fgt, "DEPS", ())
    assert "Missing" in fgt.FGT.check_compatibility(hardware())
    for file in fgt.FILES:
        path = tmp_path / file
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("policy fixture")
    assert not fgt.FGT.check_compatibility(hardware())
    assert "free" in fgt.FGT.check_compatibility(hardware(2))
    assert "CUDA" in fgt.FGT.check_compatibility(dict(hardware(), cuda=False))
    assert fgt.FGT.check_compatibility(dict(hardware(), compatible=False))


def test_windows():
    for n in range(5, 251):
        indices = []
        for a, b, l, r in fgt.windows(n):
            assert 0 <= a <= l < r <= b <= n and 5 <= b - a <= fgt.WINDOW
            indices.extend(range(l, r))
        assert indices == list(range(n))


def test_oom_circuit_breaker(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(gpu, "blocked", "")
    monkeypatch.setattr(gpu, "inspect", hardware)
    monkeypatch.setattr(gpu, "release", lambda: None)
    monkeypatch.setattr(
        selector.sam, "unload_model", lambda: events.append("SAM released")
    )
    monkeypatch.setattr(fgt.FGT, "check_compatibility", staticmethod(gpu.rejection))

    def fail(self, *args):
        events.append("FGT")
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(fgt.FGT, "process_video", fail)
    monkeypatch.setattr(
        fgt.FGT, "unload_model", lambda self: events.append("FGT released")
    )
    monkeypatch.setattr(
        selector.LaMa, "check_compatibility", staticmethod(lambda hw: "")
    )

    def stop(self):
        events.append("LaMa")
        raise RuntimeError("stop at fallback boundary")

    monkeypatch.setattr(selector.LaMa, "load_model", stop)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="fallback boundary"):
            selector.render(
                tmp_path,
                dict(frames=12),
                SimpleNamespace(objects=[1], pipeline="auto"),
                lambda _: None,
                "job",
            )
    assert events == [
        "SAM released",
        "FGT",
        "FGT released",
        "LaMa",
        "SAM released",
        "LaMa",
    ]


def test_real_fgt_export(tmp_path):
    """Opt-in diagnostic of upstream on CPU, or strict end-to-end CUDA acceptance."""
    import os, subprocess, cv2, numpy as np, sys
    from .app.services import video_processor, mask_manager, export_service

    mode = os.getenv("TEST_FGT")
    if mode not in ("cpu", "cuda"):
        pytest.skip("Set TEST_FGT=cpu for CLI diagnostics or cuda for GPU acceptance")
    d = tmp_path
    (d / "frames").mkdir()
    m = dict(height=180, width=320, frames=6, source="original.mp4", rate="24")
    base = np.random.default_rng(5).integers(10, 230, (180, 320, 3), dtype=np.uint8)
    for i in range(6):
        image = np.roll(base, i * 3, axis=1)
        mask = np.zeros((180, 320), np.uint8)
        mask[60:95, 120:155] = 1
        image[mask > 0] = (0, 0, 255)
        mask_manager.save(d / f"masks/1/{i}.png", mask)
        assert cv2.imwrite(str(d / f"frames/{i:08}.jpg"), image)
    video_processor.ff(
        "-framerate",
        "24",
        "-i",
        d / "frames/%08d.jpg",
        "-f",
        "lavfi",
        "-i",
        "sine=duration=0.25",
        d / "original.mp4",
    )
    request = SimpleNamespace(objects=[1], pipeline="auto", temporal=True)
    if mode == "cpu":
        request.pipeline = "fgt_cpu"
    result = selector.render(d, m, request, print, "job")
    assert result["pipeline"] == ("fgt_cpu" if mode == "cpu" else "fgt"), result
    video = cv2.VideoCapture(str(d / "job/clean.mp4"))
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) == 6
    ok, img = video.read()
    assert ok and img.shape == base.shape
    assert img[70:85, 130:145, 2].mean() < 230
    video.release()
