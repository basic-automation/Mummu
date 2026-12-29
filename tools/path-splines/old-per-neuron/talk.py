"""talk.py <port> <out.json>: a few answers in the model's own words, greedy, to be read by a person"""
import json, sys, urllib.request
port, out = sys.argv[1:]
ask = ["What is the capital of France, and what is it known for? Answer in two sentences.", "Explain in simple words why the sky is blue.", "Write a short, friendly email asking a colleague to move a meeting from Tuesday to Thursday.",
       "A shop sells pens at 3 for $2. How much do 12 pens cost? Show your steps.", "Write a Python function that returns the largest number in a list, without using max().", "Name three differences between a frog and a toad."]
def post(p, b): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{p}", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
said = []
for a in ask:
    p = post("/apply-template", {"messages": [{"role": "user", "content": a}]})["prompt"]; said.append([a, post("/completion", {"prompt": p, "n_predict": 160, "temperature": 0})["content"]])
json.dump(said, open(out, "w"), indent=1)
