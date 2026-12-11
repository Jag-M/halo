#!/usr/bin/env bash
# Copy the merged model from the Modal volume to a HuggingFace model repo, one file at a time through this
# computer (it has less free disk than the model is large). Refuses to upload unless the repo is private.
#   HF_TOKEN=... relay_model_to_hub.sh checkpoints/m4/merged JagMaddipatla/ministral3-14b-rtl-timing
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=$1; REPO=$2
M="env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy $HOME/.local/bin/modal"
H="$HOME/.local/bin/hf"
W=/tmp/relay-25245a; rm -rf "$W"; mkdir -p "$W"
private() { curl -s -m 30 -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/models/$REPO" | python3 -c "import sys,json; print(json.load(sys.stdin).get('private'))"; }
[ "$(private)" = "True" ] || { echo "the repo is not private: nothing uploaded"; exit 1; }
: > release/model_sha256.txt
$M volume ls halo-rtl "/$SRC" | sed "s#^$SRC/##" | while read -r name; do
  [ -n "$name" ] || continue
  [ "$name" = "README.md" ] && continue                       # the model card replaces the merge tool's note
  [ "$(private)" = "True" ] || { echo "the repo is no longer private: stopping"; exit 1; }
  $M volume get --force halo-rtl "/$SRC/$name" "$W/$name" > /dev/null 2>&1 || { echo "download failed: $name"; exit 1; }
  if [ -d "$W/$name" ]; then
    $H upload "$REPO" "$W/$name" "$name" --commit-message "Add $name" 2>&1 | grep -E "^url=|rror" | tail -1
  else
    echo "$(sha256sum "$W/$name" | cut -d' ' -f1)  $name  $(stat -c %s "$W/$name")" >> release/model_sha256.txt
    $H upload "$REPO" "$W/$name" "$name" --commit-message "Add $name" 2>&1 | grep -E "^url=|rror" | tail -1
  fi
  rm -rf "$W/$name"
  echo "done: $name ($(date -u +%H:%M:%S))"
done
$H upload "$REPO" release/MODEL_CARD.md README.md --commit-message "Model card" 2>&1 | grep -E "^url=|rror" | tail -1
echo "private: $(private)"
curl -s -m 30 -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/models/$REPO?blobs=true" | python3 -c "
import sys, json
d = json.load(sys.stdin)
have = {l.split()[1]: (l.split()[0], int(l.split()[2])) for l in open('release/model_sha256.txt')}
ok = bad = 0
for s in d.get('siblings', []):
    n = s['rfilename']
    if n in have:
        sha = (s.get('lfs') or {}).get('sha256')
        if sha is None and s.get('size') == have[n][1]: ok += 1
        elif sha == have[n][0] and s.get('size') == have[n][1]: ok += 1
        else: bad += 1; print('MISMATCH', n)
print('files on the Hub:', len(d.get('siblings', [])), '| verified against the volume copy:', ok, '| mismatched:', bad)"
