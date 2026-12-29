# How a model gets into Mummu

Mummu runs only mixtures of experts: every feed-forward layer must have a router that picks some of
its experts for each token. There is no dense path. A model that is already a mixture can be brought
in as it is; a dense model has to be converted to a mixture of experts first, and the converted file
is what Mummu loads. This page is the user side of that: where models live, what forms are taken,
what a refused file reports, and where the converted files are.

## The two ways in

**Pull a catalog model.** The built-in catalog is what `GET /api/models` lists, with an `installed`
flag per entry. `POST /api/pull` with `{"model": "<name>"}` downloads it into the models folder,
streaming progress; the chat UI's picker does the same. Catalog entries are either mixtures taken
from their own source (for example OLMoE, from Hugging Face) or models converted for Mummu and
hosted as releases (below). Pulling is the whole job: nothing else has to be set up.

**Put a model in the models folder yourself.** The models folder is `./models` beside where the
server runs, or wherever `MUMMU_MODELS_DIR` points; it is created at startup if missing. Each model
is one folder in it, and the folder's name is the model's name — letters, digits, `.`, `-` and `_`:

```
models/
  my-model/
    my-model-Q4_K_M.gguf        <- a GGUF mixture, tokenizer inside the file
  another-model/
    config.json                 <- or a safetensors checkpoint:
    model.safetensors           <-    config.json, the weights (shards and
    tokenizer.json              <-    model.safetensors.index.json are fine),
                                   and tokenizer.json beside them
```

What is in the folder is read from the file's own header, never from its name. A split GGUF
(`<name>-00001-of-00003.gguf` and its parts) is one model; an `mmproj` vision tower file belongs in
the same folder as the model it serves. A loose `.gguf` sitting directly in the models folder is not
served — it needs a folder of its own, and the refusal says so. New folders are picked up without a
restart: the folder is looked at again whenever a file in it changes. Hidden files and unfinished
downloads (`.part`, `.tmp`) are ignored.

A `pytorch_model.bin` checkpoint is not taken by the server; bring the safetensors form or a GGUF.

## Dense models are refused, and say why

A dense file — no router picking experts, in any layer — is never served, however it arrives: found
in the models folder, put under a catalog name, or called a mixture by its own header. The same goes
for a model that only looks like a mixture: a router that scores every expert alike, or whose bias
picks the same experts for every token, or always-on experts wider than what the router picks.

A refused model is not silent and does not disappear. It is listed in the `refused` array of
`GET /api/models` with its name and the reason, the server log says
`[mummu] <name> in the models folder is not served: <reason>`, and asking it to answer returns that
same reason instead of an answer. For a dense model the reason is:

> `<name>` is a dense model (…). Only mixtures of experts run here: it must be converted to a
> mixture of experts first

Other refusals name their own cause the same way: a missing `tokenizer.json`, an incomplete copy
(`<file> is not complete: <there> of <end> bytes`), a missing first shard of a split set, a file
that is not a model, an architecture Mummu does not take. Fix the cause in the folder and the model
is looked at again; there is nothing to restart and no list to edit.

## Converted models: where they are

Dense models enter Mummu as converted files: the source model is downloaded, converted to a mixture
of experts in Mummu's format, and published as a release of
[basic-automation/mummu-models](https://github.com/basic-automation/mummu-models). The catalog
already points at them, so pulling by name is all a user does — the download is checked against the
release's recorded size and sha256, parts included, and lands in the models folder under the catalog
name. The converted entries today:

- Small language models (release `lowdown-moe-v2`): `lfm2.5-350m-q4km-moe-v2`,
  `gemma-3-270m-it-q4km-moe-v2`, `qwen2.5-0.5b-instruct-q4km-moe-v2`, `qwen3.5-0.8b-q4km-moe-v2`,
  `lfm2.5-1.2b-q4km-moe-v2`, `gemma-3-1b-it-q4km-moe-v2`.
- Voice models (release `voice-moe-v1`): `whisper-tiny.en-moe`, `whisper-base.en-moe`,
  `whisper-small.en-moe`, `kokoro-82m-moe`.

A converted file downloaded by hand from that release page works the same as any other model: put
the `.gguf` in its own folder in the models folder. Its own header says what it is and how it is
spoken to, so no extra configuration travels with it.

There is no "convert this file" button in the server, and dropping a dense GGUF or checkpoint into
the models folder does not convert it — it is refused, with the reason above. If a dense model you
want is not in the catalog, it needs a converted release first; until one exists, Mummu will not run
it in any form.

## For Tang

Tang may pick any model it likes, but the model has to be converted for Mummu first. Tang's models
come from the same place as everyone else's converted files — the `basic-automation/mummu-models`
releases, pulled through the catalog — and nothing dense is offered to Tang's users in the meantime:
a model with no converted release yet is simply not in the list, rather than downloaded in a form
Mummu would refuse. Picking a new model for Tang means adding its converted release and catalog
entry, not pointing Tang at the original dense file.
