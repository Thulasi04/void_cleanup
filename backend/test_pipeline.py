from fastapi.testclient import TestClient

from .app.main import app


def test_cleanup_pipelines():
    schema = app.openapi()["components"]["schemas"]["Request"]
    assert set(schema["properties"]["pipeline"]["enum"]) == {
        "auto", "lama", "void", "propainter", "diffueraser", "vace", "vace_local"
    }
    client = TestClient(app)
    for name in ("e2hq", "fgt", "fgt_cpu"):
        response = client.post("/api/cleanup/process", json={"video_id": "0" * 32, "pipeline": name})
        assert response.status_code == 422
