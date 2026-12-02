# Third-party components

The SS2D module in `src/models/ss2d.py` was extracted from the Mamba-UNet implementation used by the research project. The release keeps its parameter layout and the four-direction scan. Its CPU implementation computes the same real-valued selective recurrence in chunks. On CUDA, it calls the installed mamba-ssm selective-scan operator. The upstream licenses are included here.

- [Mamba-UNet](https://github.com/ziyangwang007/Mamba-UNet) · [Apache 2.0](Mamba-UNet-LICENSE.txt)
- [VMamba](https://github.com/MzeroMiko/VMamba) · [MIT](VMamba-LICENSE.txt)
- [Mamba](https://github.com/state-spaces/mamba) · [Apache 2.0](Mamba-LICENSE.txt)

Libraries installed through the requirements files retain their respective licenses.
