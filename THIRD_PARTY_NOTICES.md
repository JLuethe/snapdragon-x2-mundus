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
| MoGe-3 checkpoint | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) under [Microsoft’s MoGe-3 ViT-L model card](https://huggingface.co/microsoft/moge-3-vitl) |
| Iris-360 logging dependency | [Iris-360](https://github.com/speridlabs/iris-360/blob/a0d02bbb7db24f8a5fbde17e1109d93e66c2e85e/LICENSE.md) and [FLUX](https://github.com/speridlabs/iris-360/blob/a0d02bbb7db24f8a5fbde17e1109d93e66c2e85e/LICENSE-FLUX.md) |

Setup downloads upstream repositories, dependencies and weights separately.
Review their terms before use or redistribution. The MIT grant does not
authorize commercial use or hosting of third-party components.

## MoGe-3 depth estimation

The [MoGe-3 authors](https://microsoft.github.io/MoGe-3/) are Lingyu Kong, Ruicheng Li, Ruicheng Wang, Sicheng Xu, Chengtang Yao, Jianfeng Xiang and Jiaolong Yang.

Microsoft licenses the MoGe source code under MIT, with Meta’s DINOv2 code under Apache 2.0. The [notice bundled by Sperid](https://huggingface.co/speridlabs/mundus-dev/blob/main/moge-3-vitl/LICENSE.txt) covers these source licenses. The setup script verifies that the downloaded checkpoint has the same SHA-256 as [Microsoft’s weights](https://huggingface.co/microsoft/moge-3-vitl/tree/cad1078e31a8f138e2d36af43f456832294eb814).

Use the weights for noncommercial purposes under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). When sharing the weights or adaptations, credit the creators, link the license and identify changes. Share adaptations under the same or a compatible license. Review the training dataset restrictions in [Microsoft’s MoGe-3 ViT-L model card](https://huggingface.co/microsoft/moge-3-vitl).

## X2 runtime

MIT also covers the independent integration code in `x2/`. Upstream code, changes to it, native libraries, model weights and generated outputs are outside that grant. The X2 path depends on [GGML from llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni/tree/0f7114f0cbe46ae487f6befe2ccd38afaff20ff2), the external Qualcomm SDK, FastRPC and Vulkan drivers. Their respective licenses apply. No SDK, native plugin or model weights are bundled. The courtyard image is an AI-generated example.
