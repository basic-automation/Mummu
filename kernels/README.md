# Compiled kernels a release ships

After an update, changed kernels are compiled and raced again, and a user
sees that once — in the first sentence. A release can carry that work
already done: start-up files with a card's compiled kernels and picks
(#264), taken up at startup before the first model loads.

## What a release carries

A `kernels` folder beside the executable (`mummu-serve`, or the desktop
app), holding one `*.tunes.json` file per model and card it was made for.
At startup the server takes up every such file in the folder
(`mummu::known::import_shipped`) and logs what each gave. No folder, or no
such files in it, costs nothing.

The folder is the app's own — the same trust as the binary beside it.
Compiled kernels are programs and are not checked, so a file found beside
weights is never taken this way; only what the release itself shipped.

## Making one

On a machine with the card the file is for, with the model as users will
have it (Kokoro from its converted file of experts, not the dense
`.pth` — the weights id differs):

```text
cargo run --release --example known-tunes -- card <model> <ids.txt> <voice.f32> --give kernels/kokoro-<card>.tunes.json
```

A language model takes the same form with its GGUF and no ids/voice. The
run loads the model and has it answer the way an app will, twice, so the
file holds the kernels that won and no others. Files are about 0.6 MB.

## What fits where

A file fits one card model and one CubeCL version. Kernels are keyed by
both, and by their source, so a file for another card, or from before a
CubeCL update, is simply never looked up — shipping a stale one is
harmless, it just does not help. The tunes in it still count for the same
or similar hardware as any known tune. A kernel this machine compiles
itself replaces an imported one.

Only Nvidia cards are covered today; a phone gains nothing from these
files. Which cards a release is made for is a release decision — this
folder is where the files go once it is made. The start-up files
themselves are not committed: they are made on the card, per release.
