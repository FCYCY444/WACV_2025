# Cross-domain Few-shot Object Detection with Multi-modal Textual Enrichment

PyTorch reimplementation of **CDMM-FSOD**, based on Meta-DETR.


[![arXiv](https://img.shields.io/badge/arXiv-2208.00219-b31b1b.svg)](https://arxiv.org/abs/2502.16469)
[![GitHub license](https://badgen.net/github/license/zshanggu/CDMM)](https://github.com/zshanggu/CDMM/blob/master/LICENSE)

-------


This repository accompanies the IJCV 2026 paper "[Cross-domain Few-shot Object Detection
with Multi-modal Textual Enrichment](https://link.springer.com/article/10.1007/s11263-026-02839-7)" by _Zeyu Shangguan, Daniel Seita, and
Mohammad Rostami_.

<b> [ Important Notice ] </b> &nbsp;&nbsp; CDMM-FSOD first appeared on WACV 2025 (https://ieeexplore.ieee.org/abstract/document/10943680). This repository corresponds to [the final published version accepted by  International Journal of Computer Vision  (IJCV) in 2026](https://link.springer.com/article/10.1007/s11263-026-02839-7). Please kindly be advised to refer to the latest version of the paper.

---

## Brief Introduction

CDMM-FSOD transfers a detector trained on source-domain categories to novel target
domains using only a small number of annotated instances per category. In
addition to support and query images, it consumes a rich visual description for
each target category.


<div align=center>  
<img src='.assets/motivation.png' width="95%">
</div>


<div align=center>  
<img src='.assets/CDMM-FSOD_architecture.png' width="95%">
</div>

---

## Installation

### Prerequisites

An NVIDIA GPU is required for training and evaluation. The current workspace
has been validated with:

- Linux
- Python 3.9
- PyTorch 1.12.1
- TorchVision 0.13
- CUDA-enabled NVIDIA GPU
- `cython`, `pycocotools`, `scipy`, `tqdm`, and `pytest`
- OpenAI CLIP

---

## Data Preparation

### Cross-domain Benchmarks

The CDFSOD benchmark data are **not distributed inside this repository**. The
benchmark and its evaluation protocol were introduced in:

> Yuqian Fu et al. “Cross-Domain Few-Shot Object Detection via Enhanced
> Open-Set Object Detector.” In *Computer Vision – ECCV 2024*, LNCS 15116,
> pp. 247–264. Springer, Cham (2025).
> [https://doi.org/10.1007/978-3-031-73636-0_15](https://doi.org/10.1007/978-3-031-73636-0_15)

Download the benchmark datasets from the
[CDFSOD Codabench competition](https://www.codabench.org/competitions/12873/).
After downloading, extract them outside this repository. The preparation tools
currently expect an external sibling directory named `CDFSOD-benchmark`, i.e.
`../CDFSOD-benchmark` when commands are run from the repository root. The
datasets are exposed to the loaders through symlinks under `data/`; the source
data are not copied into this repository.

The following target datasets are registered:

| Dataset | `--dataset_file` | Rich-text path |
|---|---|---|
| ArTaxOr | `artaxor` | `data/ArTaxOr/annotations/rich_text.json` |
| Clipart1k | `clipart1k` | `data/clipart1k/annotations/rich_text.json` |
| DIOR | `dior` | `data/DIOR/annotations/rich_text.json` |
| FISH | `fish` | `data/FISH/annotations/rich_text.json` |
| NEU-DET | `neu_det` | `data/NEU-DET/annotations/rich_text.json` |
| UODD | `uodd` | `data/UODD/annotations/rich_text.json` |
| SIXray | `sixray` | `data/SIXray/annotations/rich_text.json` |


Each target dataset must have this effective layout:

```text
data/<dataset>/
├── images/
└── annotations/
    ├── train.json
    ├── test.json
    ├── 1_shot.json
    ├── 5_shot.json
    ├── 10_shot.json
    └── rich_text.json
```

#### SIXray

SIXray is distributed through the
[official SIXray repository](https://github.com/MeioJane/SIXray). Please also
cite the corresponding paper:

> Caijing Miao, Lingxi Xie, Fang Wan, Chi Su, Hongye Liu, Jianbin Jiao, and
> Qixiang Ye. “SIXray: A Large-scale Security Inspection X-ray Benchmark for
> Prohibited Item Discovery in Overlapping Images.” In *Proceedings of the IEEE/CVF
> Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019.
> [arXiv:1901.00303](https://arxiv.org/pdf/1901.00303)

---

## Usage

### Perform 1/5/10-shot Fine-tuning

ArTaxOr example: this example applies the schedule table automatically:

```bash
DATASET=artaxor
DATA_DIR=ArTaxOr
SEED=1

for SHOT in 1 5 10; do
  if [ "$SHOT" -eq 1 ]; then
    EPOCHS=700
    LR=1.5e-4
    BACKBONE_LR=1.5e-5
    DROP1=350
    DROP2=600
  else
    EPOCHS=500
    LR=5e-5
    BACKBONE_LR=5e-6
    DROP1=250
    DROP2=450
  fi

  CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u main.py \
    --model CDMM-FSOD \
    --dataset_file "$DATASET" \
    --backbone resnet101 \
    --num_feature_levels 1 \
    --fewshot_finetune \
    --fewshot_seed "$SEED" \
    --num_shots "$SHOT" \
    --batch_size 1 \
    --category_codes_cls_loss \
    --resume checkpoints/MS-COCO-checkpoint.pth \
    --rich_text_file "data/$DATA_DIR/annotations/rich_text.json" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --lr_backbone "$BACKBONE_LR" \
    --lr_drop_milestones "$DROP1" "$DROP2" \
    --warmup_epochs 5 \
    --save_every_epoch 50 \
    --eval_every_epoch 50 \
    --output_dir "exps/$DATASET/paper_aligned_seed${SEED}_${SHOT}shot"
done
```

### Perform Only Inference

Evaluate the final ArTaxOr 1-shot checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -u main.py \
  --model CDMM-FSOD \
  --dataset_file artaxor \
  --backbone resnet101 \
  --num_feature_levels 1 \
  --fewshot_finetune \
  --fewshot_seed 1 \
  --num_shots 1 \
  --batch_size 1 \
  --category_codes_cls_loss \
  --resume exps/artaxor/paper_aligned_seed1_1shot/checkpoint0699.pth \
  --rich_text_file data/ArTaxOr/annotations/rich_text.json \
  --eval \
  --output_dir exps/artaxor/paper_aligned_seed1_1shot/eval
```
----------
## License

The implementation codes of CDMM-FSOD are released under the MIT license.

Please see the [LICENSE](LICENSE) file for more information.

However, prior works' licenses also apply. It is the users' responsibility to ensure compliance with all license requirements.


------------

## Citation

Please consider citing:

```bibtex
@article{shangguan2026cross,
  title={Cross-domain few-shot object detection with multi-modal textual enrichment},
  author={Shangguan, Zeyu and Seita, Daniel and Rostami, Mohammad},
  journal={International Journal of Computer Vision},
  volume={134},
  number={6},
  pages={261},
  year={2026},
  publisher={Springer}
}

@article{shangguan2025cross,
  title={Cross-domain multi-modal few-shot object detection via rich text. In 2025 IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  author={Shangguan, Zeyu and Seita, Daniel and Rostami, Mohammad},
  journal={IEEE},
  volume={1},
  number={2},
  pages={3},
  year={2025}
}
```

----------

## Acknowledgements

This implementation is built on
[Meta-DETR](https://github.com/ZhangGongjie/Meta-DETR) and Deformable DETR. It
also uses OpenAI CLIP for frozen language representations.
