<div align="center">

# Hierarchical Filtering and Refinement Classification for Few-Shot Class-Incremental Learning

Li-Jun Zhao, Zhen-Duo Chen, Xin Luo, and Xin-Shun Xu

**TMLR 2026**

[![Paper](https://img.shields.io/badge/Paper-2F6FEB?style=for-the-badge&logo=readthedocs&logoColor=white)](https://openreview.net/forum?id=7MXra1JSh8)

</div>

## 📚 Citation

```bibtex
@article{
zhao2026hierarchical,
title={Hierarchical Filtering and Refinement Classification for Few-Shot Class-Incremental Learning},
author={Li-Jun Zhao and Zhen-Duo Chen and Xin Luo and Xin-Shun Xu},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2026},
url={https://openreview.net/forum?id=7MXra1JSh8},
note={J2C Certification}
}
```

## 🛠️ Requirements

- [PyTorch >= version 1.1](https://pytorch.org)
- tqdm

## 📦 Data Preparation

We provide the source code on three benchmark datasets, i.e., CUB200, miniImageNet, and CIFAR100. 

We follow [CEC](https://github.com/icoz69/CEC-CVPR2021) setting to use the same data index_list for training.  
For CIFAR100, the dataset will be download automatically.  
For miniImagenet and CUB200, you can download from [here](https://drive.google.com/drive/folders/11LxZCQj2FRCs0JTsf_dafvTHqFn2yGSN?usp=sharing). Please unzip the downloaded file and change `data_root` to the location of the datasets:
    
    $ tar -xvf miniimagenet.tar 
    $ tar -xvzf CUB_200_2011.tgz
## 🚀 Training and Evaluation

Running the following shell scripts to train and evaluate the model with hyperparameters matching our paper.


### 🔥 Base Training

**mini_imagenet**: `run_base_miniImageNet.sh`

**cifar100**: `run_base_CIFAR100.sh`

**cub200**: `run_base_CUB200.sh`


### 🔍 Inference

**mini_imagenet**: `run_inc_prototype_miniImageNet.sh`

**cifar100**: `run_inc_prototype_CIFAR100.sh`

**cub200**: `run_inc_prototype_CUB200.sh`


## 🙏 Acknowledgment

Our project references the codes in the following repos.

- [CEC](https://github.com/icoz69/CEC-CVPR2021)
