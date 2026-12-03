# SemPLeS — 来源与导入状态

**当前状态：已导入实际源码快照。**

- 原仓库：https://github.com/NVlabs/SemPLeS
- 核查日期：2026-12-03
- 论文编号：W25-1385
- 研究方向：叶面斑块
- 许可：NVIDIA Source Code License for SemPLeS (noncommercial)

## 许可说明

Sections 2.1 and 3.1 permit redistribution under the original license with complete license and unmodified notices. Section 3.3 restricts use to noncommercial research or evaluation. Preserve all terms; do not relicense. This is a noncommercial research reference archive; all upstream licenses and third-party notices remain applicable.

核查依据：

- https://github.com/NVlabs/SemPLeS/tree/6054cd7e4d8c9d4c0c4d95469b884b45c4498021
- https://github.com/NVlabs/SemPLeS/blob/6054cd7e4d8c9d4c0c4d95469b884b45c4498021/LICENSE

## 实际快照

- 上游分支：`main`
- 固定提交：`6054cd7e4d8c9d4c0c4d95469b884b45c4498021`
- 导入范围：整个仓库的已跟踪文件。指定子目录时，同时保留根目录文件。
- 已复制上游文件：114；其中代码文件：77。
- 上游源码按字节保留；未运行其安装、训练或其他程序。
- 超过 20 MiB 的文件、Git LFS 指针及对象、子模块和指向项目外部的软链接不在本快照内。
- 逐文件 SHA、实际省略项及统计：[`导入记录`](../import-reports/wacv2025-results/SemPLeS.json)。

## 原始输入清单（存档）

以下文字保留上传清单的原貌，其中“待下载”等历史描述不代表当前状态；以本页顶部及导入记录为准。

### 叶面斑块

W25-1385

Semantic Prompt Learning for Weakly-Supervised Semantic Segmentation

- 弱监督语义分割实现。查看语义提示伪掩膜生成和在线重训练组件。 [源码仓库](https://github.com/NVlabs/SemPLeS)
- 查看 [OnlineRetraining](https://github.com/NVlabs/SemPLeS/tree/main/OnlineRetraining)、[models.py](https://github.com/NVlabs/SemPLeS/blob/main/models.py)、[models123.py](https://github.com/NVlabs/SemPLeS/blob/main/models123.py)。[仓库许可文件](https://github.com/NVlabs/SemPLeS/blob/main/LICENSE)。
