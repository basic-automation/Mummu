#!/usr/bin/env python3
"""Every served model answers different requests in a row, correctly, over HTTP.

    bench/serve-answers.py <mummu-serve> <backend> <name>=<model.gguf> ...

Starts the server once per model with its own model and cache directories and
sends it, one after another: six questions with known answers (each prompt of a
different length), a second turn that shares the first's prefix, a JSON-only
request, and four questions at once. Fails on a wrong answer, an HTTP error, or
a panic or device failure in the server's log: a panic on a device thread can
leave the text looking right (2026-12-22).

--time N times the server too: N repeats of a short and a long prompt, each
prompt new to the prefix store, greedy, streamed; prints the first-token and
decode medians, the load, and the server's memory.
--work DIR keeps the caches (the tune) and logs between runs.
"""
import argparse, json, os, re, shutil, signal, statistics, subprocess, sys, tempfile, threading, time, urllib.request

ASK = [
    ("What is the capital of France? Answer in one short sentence.", ["paris"]),
    ("Name the largest planet in our solar system.", ["jupiter"]),
    ("I have three apples and buy four more. How many apples do I have now? Give the number.", ["7", "seven"]),
    ("Which ocean lies between Europe and North America? One sentence.", ["atlantic"]),
    ("Here is a list of animals: a sparrow, a salmon, an oak, a wolf. Exactly one entry of that list is not an animal but a tree. Which one is it?", ["oak"]),
    ("What color do you get when you mix blue and yellow paint?", ["green"]),
]
BAD = re.compile(r"panicked at|CAPTURE_INVALIDATED|SendError|device failed|out of device memory|did not complete", re.I)
FILLER = "The river runs past the old mill, and the town keeps its market there on every second day of the week. "


class Server:
    def __init__(self, binary, backend, name, gguf, work, port):
        self.name, self.url = name, f"http://127.0.0.1:{port + 1}/v1/chat/completions"
        models = os.path.join(work, "models")
        os.makedirs(os.path.join(models, name), exist_ok=True)
        link = os.path.join(models, name, os.path.basename(gguf))
        if not os.path.exists(link):
            os.symlink(os.path.realpath(gguf), link)
        tower = os.environ.get("MMPROJ")
        if tower:
            t = os.path.join(models, name, os.path.basename(tower))
            if not os.path.exists(t):
                os.symlink(os.path.realpath(tower), t)
        self.log = os.path.join(work, f"{name}-{backend}.log")
        env = {**os.environ, "MUMMU_MODELS_DIR": models, "MUMMU_CACHE_DIR": os.path.join(work, "cache"),
               "MUMMU_BACKEND": backend, "MUMMU_ADDR": f"127.0.0.1:{port}", "MUMMU_OLLAMA_ADDR": f"127.0.0.1:{port + 1}"}
        self.p = subprocess.Popen([binary], stdout=open(self.log, "w"), stderr=subprocess.STDOUT, env=env)
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2)
                return
            except OSError:
                if self.p.poll() is not None:
                    break
                time.sleep(0.5)
        raise SystemExit(f"the server did not start: {self.log}")

    def chat(self, messages, tokens=48, **more):
        """(text, seconds to the first token, seconds after it, tokens)"""
        body = {"model": self.name, "messages": messages, "max_tokens": tokens, "temperature": 0, "stream": True, **more}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"content-type": "application/json"})
        t0, first, text, n = time.time(), None, "", 0
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                event = json.loads(line[5:])
                if "error" in event:
                    raise RuntimeError(event["error"])
                piece = (event["choices"][0].get("delta") or {}).get("content") if event.get("choices") else None
                if piece:
                    first = first or time.time()
                    text, n = text + piece, n + 1
        end = time.time()
        return text, (first or end) - t0, end - (first or end), n

    def memory(self):
        status = open(f"/proc/{self.p.pid}/status").read()
        peak = int(re.search(r"VmHWM:\s+(\d+)", status)[1]) // 1024
        rss = int(re.search(r"VmRSS:\s+(\d+)", status)[1]) // 1024
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        card = [int(x.split(",")[1]) for x in out.splitlines() if x.split(",")[0].strip() == str(self.p.pid)]
        return rss, peak, sum(card)

    def stop(self):
        self.p.send_signal(signal.SIGTERM)
        try:
            self.p.wait(20)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()


def user(text):
    return {"role": "user", "content": text}


def check(s):
    bad = []

    def ask(label, messages, want, **more):
        try:
            text, ttft, _, _ = s.chat(messages, **{"tokens": 200, **more})
        except Exception as e:  # any failure is a finding
            text, ttft = f"<{type(e).__name__}: {e}>", 0
        ok = want(text) if callable(want) else any(w in text.lower() for w in want)
        print(f"  {'ok ' if ok else 'BAD'} {label:<11} {ttft * 1e3:7.0f} ms  {' '.join(text.split())[:110]}", flush=True)
        if not ok:
            bad.append(label)
        return text

    for i, (q, want) in enumerate(ASK):
        first = ask(f"request {i + 1}", [user(q)], want)
        if i == 0:
            opening = [user(q), {"role": "assistant", "content": first}]
    ask("second turn", [*opening, user("And the capital of Italy?")], ["rome"])
    ask("third turn", [*opening, user("And the capital of Spain?")], ["madrid"])

    def is_json(text):
        try:
            json.loads(text)
            return True
        except ValueError:
            return False

    ask("json", [user('Reply with a JSON object with the single key "city" set to the capital of Japan.')], is_json, tokens=64, response_format={"type": "json_object"})
    together = [threading.Thread(target=ask, args=(f"at once {i + 1}", [user(q)], want)) for i, (q, want) in enumerate(ASK[:4])]
    [t.start() for t in together]
    [t.join() for t in together]
    ask("after", [user(ASK[1][0])], ASK[1][1])
    return bad


def timing(s, reps):
    out = {}
    for label, words in (("short", 1), ("long", 22)):
        ttft, rate = [], []
        for i in range(reps + 1):
            # The number first: no prompt shares a prefix worth resuming.
            text = f"Entry {i * 7919 + words} of the log. " + FILLER * words + "Write a long story about this town."
            _, first, rest, n = s.chat([user(text)], tokens=128)
            if i and n > 1:  # the first settles kernels
                ttft.append(first * 1e3)
                rate.append((n - 1) / rest)
        out[label] = (ttft, rate)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("binary")
    a.add_argument("backend")
    a.add_argument("models", nargs="+")
    a.add_argument("--work")
    a.add_argument("--port", type=int, default=18295)
    a.add_argument("--time", type=int, default=0)
    a.add_argument("--no-check", action="store_true")
    a = a.parse_args()
    work = a.work or tempfile.mkdtemp(prefix="serve-answers-")
    failed = []
    for m in a.models:
        name, gguf = m.split("=", 1)
        print(f"== {name} on {a.backend}", flush=True)
        s = Server(a.binary, a.backend, name, gguf, work, a.port)
        try:
            t = time.time()
            bad = []
            try:
                s.chat([user("Say hello.")], tokens=8)
                print(f"  first answer after {time.time() - t:.2f} s (the load in it)", flush=True)
            except Exception as e:  # the requests after it still count
                print(f"  BAD the first request: {str(e)[:200]}", flush=True)
                bad.append("the first request")
            bad += [] if a.no_check else check(s)
            for label, (ttft, rate) in (timing(s, a.time) if a.time else {}).items():
                f = lambda v, p: f"{statistics.median(v):.{p}f} [{min(v):.{p}f}..{max(v):.{p}f}]"
                print(f"  TIME {label}: ttft {f(ttft, 1)} ms, decode {f(rate, 1)} tok/s, n={len(ttft)}")
            rss, peak, card = s.memory()
            print(f"  MEMORY rss {rss} MiB, peak {peak} MiB, card {card} MiB")
        finally:
            s.stop()
        lines = [l.strip() for l in open(s.log, errors="replace") if BAD.search(l)]
        for l in lines[:5]:
            print(f"  LOG {l[:200]}")
        if bad or lines:
            failed.append(f"{name}: {', '.join(bad) or 'failures in the log'} ({s.log})")
    if not a.work and not failed:
        shutil.rmtree(work)
    print("FAILED\n  " + "\n  ".join(failed) if failed else "every answer right")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
