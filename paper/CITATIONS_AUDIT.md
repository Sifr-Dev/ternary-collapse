# Citations audit: paper/references.bib

Every entry was verified live during the Phase 2 finalization session against
the arXiv export API (export.arxiv.org, title + full author list + year) or the
tech-report record. No citation is fabricated; no DOI is asserted unless seen on
a verified record (none of the arXiv entries below carry a DOI, so none is
claimed). Verification date: 2026-12-22 (UTC).

| Key | Verified source | Confirmed title / authors / year |
|---|---|---|
| `bitnet158` | arXiv 2402.17764 | The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits; Ma, Wang, Ma, Wang, Wang, Huang, Dong, Wang, Xue, Wei; 2024 |
| `twn` | arXiv 1605.04711 | Ternary Weight Networks; Li, Liu, Wang, Zhang, Yan; 2016 |
| `ttq` | arXiv 1612.01064 | Trained Ternary Quantization; Zhu, Han, Mao, Dally; 2016 |
| `gcnn` | arXiv 1602.07576 | Group Equivariant Convolutional Networks; Cohen, Welling; 2016 |
| `binaryconnect` | arXiv 1511.00363 | BinaryConnect: Training Deep Neural Networks with binary weights during propagations; Courbariaux, Bengio, David; 2015 |
| `binarynet` | arXiv 1602.02830 | Binarized Neural Networks: Training DNNs with Weights and Activations Constrained to +1 or -1; Courbariaux, Hubara, Soudry, El-Yaniv, Bengio; 2016 |
| `vgg` | arXiv 1409.1556 | Very Deep Convolutional Networks for Large-Scale Image Recognition; Simonyan, Zisserman; 2014 |
| `fmnist` | arXiv 1708.07747 | Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms; Xiao, Rasul, Vollgraf; 2017 |
| `ste` | arXiv 1308.3432 | Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation; Bengio, Léonard, Courville; 2013 |
| `cifar10` | University of Toronto tech report | Learning Multiple Layers of Features from Tiny Images; Krizhevsky; 2009 (no DOI/arXiv; standard dataset citation) |

Notes:

- The arXiv API returns "Matthieu Courbariaux" for both BinaryConnect and
  BinaryNet; that spelling is used (not "Mathieu").
- The BitNet b1.58 author list is the full ten-author list returned by arXiv.
- `cifar10` is a tech report, not a paper; it is cited as such with no DOI.
- The "ternary collapse" phenomenon studied here is this work's contribution;
  it is not attributed to any cited paper.
