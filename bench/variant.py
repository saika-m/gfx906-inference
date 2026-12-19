"""Restart DeepSeek with a variant of the production config and benchmark it.

usage: variant.py NAME [KEY=VALUE | KEY=- | --arg FLAG VALUE | --exe PATH | --config FILE ...] [--tests T] [--depth N]
                  [--no-restart]
--exe runs another maya-ds4 binary; --config starts from another config file instead of production's.
KEY=VALUE sets an engine env var, KEY=- removes it; --arg FLAG VALUE sets or replaces an engine argument
(--arg FLAG - removes it).
The production config file is never modified.
"""
import json
import os
import pathlib
import subprocess
import sys
import time

import requests

BASE = pathlib.Path(os.environ.get("BASE", "/opt/gfx906"))
PROD = BASE / "maya/maya-deepseek-1214-maya-m-hip.json"
HERE = pathlib.Path(__file__).resolve().parent


def main():
    argv = sys.argv[1:]
    name, rest = argv[0], argv[1:]
    base_cfg = PROD
    if "--config" in rest:
        k = rest.index("--config")
        base_cfg = pathlib.Path(rest[k + 1])
        del rest[k:k + 2]
    cfg = json.loads(base_cfg.read_text())
    bench = []
    restart = "--no-restart" not in rest
    rest = [a for a in rest if a != "--no-restart"]
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--arg":
            flag, val = rest[i + 1], rest[i + 2]
            args = cfg["args"]
            if val == "-":
                if flag in args:
                    del args[args.index(flag):args.index(flag) + 2]
            elif flag in args:
                args[args.index(flag) + 1] = val
            else:
                args += [flag, val]
            i += 3
        elif a == "--exe":
            cfg["exe"] = rest[i + 1]
            i += 2
        elif a in ("--tests", "--depth", "--team", "--repeat", "--mix"):
            bench += [a, rest[i + 1]]
            i += 2
        else:
            k, v = a.split("=", 1)
            if v == "-":
                cfg["env"].pop(k, None)
            else:
                cfg["env"][k] = v
            i += 1
    path = HERE / f"cfg-{name}.json"
    path.write_text(json.dumps(cfg, indent=1))
    os.chmod(path, 0o600)
    since = time.strftime("%F %T")
    if restart:
        subprocess.run(["systemctl", "--user", "stop", "deepseek-1214.service"], check=False)
        since = time.strftime("%F %T")
        subprocess.run([str(BASE / "start.sh"), "6"], env=dict(os.environ, MAYA_CONFIG=str(path)), check=True)
    else:
        since = subprocess.run(["systemctl", "--user", "show", "deepseek-1214.service", "-p", "ActiveEnterTimestamp",
                                "--value"], capture_output=True, text=True).stdout.strip()
    t0 = time.time()
    s = requests.Session()
    s.trust_env = False
    while True:
        time.sleep(10)
        if subprocess.run(["systemctl", "--user", "is-active", "--quiet", "deepseek-1214.service"]).returncode:
            raise SystemExit(f"{name}: the model service stopped while starting; journalctl --user -u deepseek-1214")
        try:
            h = s.get("http://127.0.0.1:8080/health", timeout=5).json()
            if h.get("status") == "ok" and not h.get("unloaded"):
                break
        except (requests.RequestException, ValueError):
            pass
        if time.time() - t0 > 5400:
            raise SystemExit(f"{name}: not ready after 90 min")
    print(f"{name}: ready in {time.time() - t0:.0f} s", flush=True)
    log = subprocess.run(["journalctl", "--user", "-u", "deepseek-1214.service", "--since", since, "-o", "cat",
                          "--no-pager"], capture_output=True, text=True).stdout
    keep = [l for l in log.splitlines() if l.startswith("ds4: CUDA") or "split" in l or "WARNING" in l
            or "tensor parallel" in l or "ready:" in l]
    (HERE / f"{name}-engine.txt").write_text("\n".join(keep) + "\n")
    subprocess.run([sys.executable, str(HERE / "dsbench.py"), "--label", name, "--out", str(HERE / "results.jsonl"),
                    *bench], check=True)


if __name__ == "__main__":
    main()
