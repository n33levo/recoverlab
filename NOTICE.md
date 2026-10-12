# Sources and Notices

**Software**
RecoverLab builds patched versions of three libraries. Exact revisions and archive
hashes are in `dependencies.json`; downloaded sources keep their upstream licenses
inside `.deps/`.

| Library | Upstream | License |
| --- | --- | --- |
| Rapier | [dimforge/rapier](https://github.com/dimforge/rapier) | Apache-2.0 |
| Datasets | [huggingface/datasets](https://github.com/huggingface/datasets) | Apache-2.0 |
| FAISS | [facebookresearch/faiss](https://github.com/facebookresearch/faiss) | MIT |

**DiSECt Recordings**
The cutting-force simulation recordings come from Eric Heiden and collaborators,
NVIDIA, published with DiSECt at RSS 2021. Dataset revision:
`ff90165070335bb8033000373d2d20c6aac13edd`.

[Dataset documentation and license](https://github.com/NVlabs/DiSECt/blob/ff90165070335bb8033000373d2d20c6aac13edd/dataset/README.md):
Creative Commons Attribution-NonCommercial 4.0 International.
Archived force recordings and derived figures retain that source attribution.
They are published simulation records, not physical experiments by RecoverLab.

**Quantified Knife Project**
The physical cutting recordings come from Seattle Ultrasonics, 2024.
[Source repository](https://github.com/seattleultrasonics/Quantified-Knife-Project/tree/e07ab76d42139d56f5ee5f8cb2be33b9840b9769).
The repository has an MIT license; its workbook also contains partial Creative
Commons text. The original workbook and raw measurements stay in the local cache.
This repository contains derived evaluation results and selected labeled plots.
These recordings were collected by Seattle Ultrasonics, not RecoverLab.

The source receipts identify the files used in each experiment. Reusing this
project's results does not replace the upstream data or software licenses.
