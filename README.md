# About
This repository features the implementations of the paper "Time reversal of Volterra generative diffusion models". 

# Install
Do

```bash
git clone git@github.com:zgbkdlm/vdiff.git
cd vdiff
uv sync
```

By default, the JAX configuration uses GPU. 
To use CPU, set `JAX_PLATFORMS=cpu`.

# How to reproduce the results
Go to folder `./experiments` and use this as the working folder. 
Run any experiment from there. 

# Cite
Please cite our paper using the bibtex as follows. 

```bibtex
@article{Zhao2026vdiff,
    title = {Time reversal of Volterra generative diffusion models},
    author = {Zhao, Zheng and Kang, Jiayi and Daems, Rembert and Opper, Manfred and Naesseth Andersson, Christian},
    journal = {arXiv preprint arXiv:xxxx.xxxxx},
    year = {2026}
}
```

# Contact
Zheng Zhao, Linköping University, https://zz.zabemon.com.

# License
Mozilla Public License Version 2.0
