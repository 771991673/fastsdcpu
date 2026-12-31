"""Mock-pipeline tests: MCP + /api/icon + finalize. No model download.
Run: python -m pytest nas-icon-mcp/test_server.py  (or plain python, see main)
"""
import base64, io, os, sys, tempfile
os.environ["RESULTS_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient


class FakePipe:
    timings = {"steps": [1.0, 1.0]}
    def __call__(self, prompt, width=512, height=512, num_inference_steps=2, seed=None):
        im = Image.new("RGB", (width, height), (255, 255, 255))
        d = ImageDraw.Draw(im)
        d.ellipse([150, 150, 362, 362], fill=(220, 40, 40))
        return type("R", (), {"images": [im]})()


server._state["pipe"] = FakePipe()
server._state["device_used"] = "GPU"
server._state["load_seconds"] = 1.0
client = TestClient(server.app)


def test_health():
    r = client.get("/health").json()
    assert r["ok"] and r["experimental"] and r["device_used"] == "GPU"


def test_api_icon_appmaster_shape():
    r = client.post("/api/icon", json={"subject": "red apple", "style": "game",
                                       "background": "gradient", "output_size": 1024}).json()
    assert r["error"] is None and len(r["images"]) == 1
    im = Image.open(io.BytesIO(base64.b64decode(r["images"][0])))
    assert im.size == (1024, 1024)
    assert im.convert("RGBA").getpixel((2, 2))[3] == 255  # opaque


def test_mcp_tools():
    init = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                     "params": {"protocolVersion": "2025-03-26"}}).json()
    assert init["result"]["serverInfo"]["name"] == "nas-flux3-klein-icon"
    tools = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).json()
    assert [t["name"] for t in tools["result"]["tools"]] == ["generate_icon", "get_system_info"]
    call = client.post("/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                     "params": {"name": "generate_icon",
                                                "arguments": {"subject": "golden sword", "seed": 7}}}).json()
    content = call["result"]["content"]
    assert content[0]["type"] == "image" and content[0]["mimeType"] == "image/png"
    im = Image.open(io.BytesIO(base64.b64decode(content[0]["data"])))
    assert im.size == (1024, 1024)


if __name__ == "__main__":
    test_health(); test_api_icon_appmaster_shape(); test_mcp_tools()
    print("ALL TESTS PASS")
