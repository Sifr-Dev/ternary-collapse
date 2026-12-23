# Citations audit: paper/references.bib

Independent re-verification for the Phase 2 paper. Every entry was checked
against the source record, not against the previous audit note: nine entries
through the arXiv export API (`export.arxiv.org/api/query?id_list=`, HTTPS) on
2026-12-23, and the CIFAR-10 entry against its tech-report record. For each
entry the returned title string, the full author list and the year were compared
character by character with the BibTeX fields. No entry was added, and no
citation in the paper refers to a key that is not listed here.

## Verified entries

| Key | Record | Title as returned | Authors as returned | Year |
|---|---|---|---|---|
| `bitnet158` | arXiv 2402.17764 | The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits | Ma, Wang, Ma, Wang, Wang, Huang, Dong, Wang, Xue, Wei (10) | 2024 |
| `twn` | arXiv 1605.04711 | Ternary Weight Networks | Li, Liu, Wang, Zhang, Yan | 2016 |
| `ttq` | arXiv 1612.01064 | Trained Ternary Quantization | Zhu, Han, Mao, Dally | 2016 |
| `gcnn` | arXiv 1602.07576 | Group Equivariant Convolutional Networks | Cohen, Welling | 2016 |
| `binaryconnect` | arXiv 1511.00363 | BinaryConnect: Training Deep Neural Networks with binary weights during propagations | Courbariaux, Bengio, David | 2015 |
| `binarynet` | arXiv 1602.02830 | Binarized Neural Networks: Training Deep Neural Networks with Weights and Activations Constrained to +1 or -1 | Courbariaux, Hubara, Soudry, El-Yaniv, Bengio | 2016 |
| `vgg` | arXiv 1409.1556 | Very Deep Convolutional Networks for Large-Scale Image Recognition | Simonyan, Zisserman | 2014 |
| `fmnist` | arXiv 1708.07747 | Fashion-MNIST: A Novel Image Dataset for Benchmarking Machine Learning Algorithms | Xiao, Rasul, Vollgraf | 2017 |
| `ste` | arXiv 1308.3432 | Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation | Bengio, Leonard, Courville | 2013 |
| `cifar10` | University of Toronto technical report | Learning Multiple Layers of Features from Tiny Images | Krizhevsky | 2009 |

## Field notes

- The arXiv API returns `Matthieu Courbariaux` for both BinaryConnect and
  BinaryNet. That spelling is used, not `Mathieu`.
- The BitNet b1.58 author list is the full ten-author list; earlier secondary
  sources abbreviate it.
- `gcnn`, `binaryconnect`, `binarynet` and `vgg` carry their published venue
  (`booktitle`) in addition to the arXiv identifier, because each appeared at a
  venue that is certain: ICML 2016, NeurIPS 2015, NeurIPS 2016 and ICLR 2015
  respectively. For `vgg` the venue year (2015) differs from the arXiv posting
  year (2014), and the entry states both.
- `twn`, `ttq` and `bitnet158` are cited as preprints. A journal version of
  `twn` and workshop versions of `ttq` exist, but neither venue is asserted here
  because the exact record was not verified in this pass.
- `cifar10` is a technical report, not a paper. It carries no DOI and no arXiv
  identifier, and none is claimed.
- No DOI is asserted for any entry, because none was seen on a verified record.
- The "ternary collapse" phenomenon studied in this paper is the contribution of
  this work and is not attributed to any cited paper.

## Not cited, deliberately

No entry in the bibliography is uncited, and no claim in the paper rests on a
source that is not in the bibliography. Where the paper needed a fact that no
verified source supports, the claim was removed rather than cited loosely.
