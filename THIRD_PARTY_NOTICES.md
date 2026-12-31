# License scope

The [MIT license](LICENSE) covers JLuethe’s independent contributions in
`scene.py`, `export.py`, `preview.py`, `viewer.html`, `env.sh`, `setup.sh`,
the dependency list, repository configuration and documentation. Upstream
materials and modifications to them retain their separate terms.

| Material | Terms |
|---|---|
| Mundus Dev, including FastSplats | [Sperid Mundus Dev](licenses/Mundus.md) |
| Orb and the CPU loader changes in `orb.patch` | [Sperid Orb](licenses/Orb.md) |
| MoGe and the deferred refiner import in `moge.patch` | [Microsoft and third-party notices](licenses/MoGe.txt) |
| MoGe-3 checkpoint | [Terms distributed with the checkpoint](https://huggingface.co/speridlabs/mundus-dev/blob/main/moge-3-vitl/LICENSE.txt) |
| Iris-360 logging dependency | [Iris-360](https://github.com/speridlabs/iris-360/blob/a0d02bbb7db24f8a5fbde17e1109d93e66c2e85e/LICENSE.md) and [FLUX](https://github.com/speridlabs/iris-360/blob/a0d02bbb7db24f8a5fbde17e1109d93e66c2e85e/LICENSE-FLUX.md) |

Setup downloads upstream repositories, dependencies and weights separately.
Review their terms before use or redistribution. The MIT grant does not
authorize commercial use or hosting of third-party components.


## X2 runtime

MIT also covers the independent integration code in `x2/`. Upstream code, changes to it, native libraries, model weights and generated outputs are outside that grant. The X2 path depends on [GGML from llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni/tree/0f7114f0cbe46ae487f6befe2ccd38afaff20ff2), the external Qualcomm SDK, FastRPC and Vulkan drivers. Their respective licenses apply. No SDK, native plugin or model weights are bundled. The courtyard image is an AI-generated example.
