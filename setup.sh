#!/bin/bash
set -eu
cd "$(dirname "$0")"
checkout(){
    if [[ ! -d "$1" ]]; then
        git clone --filter=blob:none "https://github.com/$2.git" "$1"
        git -C "$1" checkout --detach "$3"
    fi
    test "$(git -C "$1" rev-parse HEAD)" = "$3"
    if [[ -e "$1.patch" ]] && ! git -C "$1" apply --reverse --check "../$1.patch" 2>/dev/null; then
        git -C "$1" apply "../$1.patch"
    fi
}
checkout upstream speridlabs/mundus-dev f6d984f9221ceccda9e2c3973ed7e9b200abe08b
checkout iris speridlabs/iris-360 a0d02bbb7db24f8a5fbde17e1109d93e66c2e85e
checkout orb speridlabs/orb 7202a2c46f8e310ea5c1b1ae79d804e1f7904028
checkout moge microsoft/MoGe 74fbce054ebed49800de42d0ad0e83495065719a
test -d .venv || uv venv -p 3.12
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cpu -r requirements.txt
if [[ ! -f model.pt ]]; then
    curl -fL --retry 2 -o model.pt.tmp https://huggingface.co/speridlabs/mundus-dev/resolve/main/moge-3-vitl/model.pt
    mv model.pt.tmp model.pt
fi
echo '9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925  model.pt' | sha256sum -c -
