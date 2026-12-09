# About
This repository features the implementation of our paper "Time reversal of Volterra generative diffusion models". 
Please see our preprint at https://arxiv.org/abs/2612.12799.

# Install
Do

```bash
git clone git@github.com:zgbkdlm/vdiff.git
cd vdiff
```

Then
```bash
uv sync
```

or 
```bash
uv sync --extra cuda13
```
if you have a GPU.

# How to reproduce the results
Go to folder `./experiments` and use this as the working folder. 
Run any experiment from there. 

# Cite
Please cite our paper using the bibtex as follows. 

```bibtex
@article{Zhao2026vdiff,
    title = {Time reversal of Volterra generative diffusion models},
    author = {Zhao, Zheng and Kang, Jiayi and Daems, Rembert and Opper, Manfred and Naesseth, Christian Andersson},
    journal = {arXiv preprint arXiv:2612.12799},
    year = {2026}
}
```

# Contact
Zheng Zhao, Linköping University, https://zz.zabemon.com.

# License
Mozilla Public License Version 2.0
