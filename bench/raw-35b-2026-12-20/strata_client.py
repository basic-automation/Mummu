import json, sys, time, urllib.request
URL="http://127.0.0.1:8080/v1/chat/completions"
WORDS="the quick brown fox jumps over a lazy dog while seven bright stars watch quietly above old green hills ".split()
NONCE=sys.argv[1] if len(sys.argv)>1 else ""
def text(nw): return NONCE+" "+" ".join(WORDS[i % len(WORDS)] + ("" if i % 13 else ".") for i in range(nw))
def call(messages, max_tokens):
    body=json.dumps({"model":"x","messages":messages,"max_tokens":max_tokens,"temperature":0,"stream":True,
                     "stream_options":{"include_usage":True},"chat_template_kwargs":{"enable_thinking":False}}).encode()
    req=urllib.request.Request(URL,body,{"Content-Type":"application/json"})
    t0=time.monotonic(); first=None; n=0; usage=None; out=[]; tlast=None
    with urllib.request.urlopen(req,timeout=900) as r:
        for line in r:
            line=line.strip()
            if not line.startswith(b"data:"): continue
            d=line[5:].strip()
            if d==b"[DONE]": break
            j=json.loads(d)
            if j.get("usage"): usage=j["usage"]
            for c in j.get("choices",[]):
                delta=c.get("delta",{})
                s=(delta.get("content") or "")+(delta.get("reasoning_content") or "")
                if s:
                    now=time.monotonic()
                    if first is None: first=now
                    n+=1; tlast=now; out.append(s)
    ct=(usage or {}).get("completion_tokens", n)
    tg = (ct-1)/(tlast-first) if first and tlast>first and ct>1 else None
    return {"ttft_ms":(first-t0)*1e3 if first else None,"tg":tg,"prompt_tokens":(usage or {}).get("prompt_tokens"),"completion_tokens":ct,"text":"".join(out)}
res={}
# words->tokens ~1.2-1.3 for this text; usage reports the real count
for name,nw in [("p128",95),("p512",390),("p4096",3150)]:
    res[name]=call([{"role":"user","content":text(nw)+"\nSummarize."}],8)
res["tg128"]=call([{"role":"user","content":NONCE+" Write a long story about a lighthouse keeper."}],128)
m1=[{"role":"user","content":text(390)+"\nSummarize in one sentence."}]
r1=call(m1,32); res["turn1"]=r1
m2=m1+[{"role":"assistant","content":r1["text"]},{"role":"user","content":"Now name three colours."}]
res["turn2"]=call(m2,8)
for v in res.values(): v.pop("text",None)
print("STRATA_JSON "+json.dumps(res)); sys.stdout.flush()
