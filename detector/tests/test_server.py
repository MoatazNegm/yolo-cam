import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cv2, numpy as np
import server


def jpg(w, h):
    ok, buf = cv2.imencode(".jpg", np.zeros((h, w, 3), np.uint8))
    assert ok
    return buf.tobytes()


def test_jpeg_size_reads_header():
    assert server.jpeg_size(jpg(320, 200)) == (320, 200)
    assert server.jpeg_size(jpg(17, 301)) == (17, 301)


def test_jpeg_size_rejects_garbage():
    assert server.jpeg_size(b"") is None
    assert server.jpeg_size(b"\x00\x01\x02\x03\x04") is None
    assert server.jpeg_size(b"\xff\xd8\xff") is None


def test_infer_rejects_bad_and_huge_without_model():
    assert server.infer("fast", b"", 0.3) == {"error": "bad image"}
    assert server.infer("fast", b"notajpeg", 0.3) == {"error": "bad image"}
    assert server.infer("fast", jpg(5000, 10), 0.3) == {"error": "image too large"}


def test_parse_conf_rejects_non_finite_and_clamps():
    assert server.parse_conf(float("nan"), 0.4) == 0.4
    assert server.parse_conf(float("inf"), 0.4) == 0.4
    assert server.parse_conf(-float("inf"), 0.4) == 0.4
    assert server.parse_conf(json.loads('{"c": NaN}')["c"], 0.3) == 0.3
    assert server.parse_conf("abc", 0.4) == 0.4 and server.parse_conf(None, 0.4) == 0.4
    assert server.parse_conf(5, 0.4) == 0.99 and server.parse_conf(0, 0.4) == 0.01
    assert server.parse_conf("0.5", 0.4) == 0.5
