import json
import socket
import urllib.parse
import urllib.request
from pathlib import Path

URLS = [
    "https://pypi.org/simple/vllm/",
    "https://wheels.vllm.ai/0.26.0/cu130/",
    "https://download.pytorch.org/whl/cu130/",
    "https://huggingface.co/",
]


def check_url(url: str) -> dict:
    host = urllib.parse.urlparse(url).hostname
    res = {"url": url, "host": host, "dns_ok": False, "http_ok": False}
    try:
        infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        res["dns_ok"] = len(infos) > 0
        res["ips"] = sorted({i[4][0] for i in infos})[:4]
    except Exception as e:
        res["dns_error"] = repr(e)
        return res

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "python-acl2027-net-check"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            status = getattr(resp, "status", 200)
            sample = resp.read(256)
            res["http_status"] = int(status)
            res["http_ok"] = (200 <= int(status) < 400) and len(sample) > 0
    except Exception as e:
        res["http_error"] = repr(e)
    return res


def main():
    results = [check_url(u) for u in URLS]
    all_passed = all(r["dns_ok"] and r["http_ok"] for r in results)
    report = {
        "verdict": "PASS" if all_passed else "FAIL",
        "all_passed": all_passed,
        "checks": results,
    }
    Path("/kaggle/working/acc7_net_check.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
