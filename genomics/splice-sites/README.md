# Splice sites in human chromosome 22: BioPerl + a 1D CNN

[**View the notebook on nbviewer**](https://nbviewer.org/github/marcontk/AI-Telar-examples/blob/main/genomics/splice-sites/splice_sites_chr22_bioperl.ipynb)
(GitHub's notebook preview garbles Perl code: it reads `$...$` as LaTeX.)

When a gene is copied into RNA, some stretches (**introns**) are cut out and the rest (**exons**) are joined.
An intron almost always starts with **GT** (the **donor** site) and ends with **AG** (the **acceptor** site).
But GT and AG also turn up by chance about once every 16 bases, so the dinucleotide by itself says very little:
what makes a site real is the *context* around it.

This notebook goes from the raw genome to a trained network, all in Perl:

| step | what does it |
|---|---|
| read the chromosome (FASTA) | `Bio::SeqIO` |
| read the gene annotation (GTF = GFF 2.5) | `Bio::Tools::GFF` |
| reverse-complement the genes on the minus strand | `Bio::PrimarySeq` |
| sequences to a `(N, 400, 4)` tensor | `AI::Telar::Bio::one_hot` |
| the network | `AI::Telar::Peras` |
| accuracy, precision/recall/F1, confusion matrix | [`PDL::ML::Metrics`](https://metacpan.org/pod/PDL::ML::Metrics) |

Each sample is a 400-base window, oriented in the gene's direction, with the dinucleotide in the center.
Three classes:

| class | what it is |
|---|---|
| 0 none | a decoy: a GT or AG inside a gene that is **not** a splice site |
| 1 donor | start of an intron (GT) |
| 2 acceptor | end of an intron (AG) |

The decoys carry the same central dinucleotide as the real sites, so a model cannot win by looking at the center.

## Data

Both files are downloaded by the notebook the first time it runs:

- Chromosome 22 of the human reference genome (hg38), from
  [UCSC](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/): `chr22.fa.gz`, 12 MB.
- The GENCODE *basic* gene annotation, release 50, from [gencodegenes.org](https://www.gencodegenes.org/human/).
  It covers the whole genome (about 3 GB uncompressed); only the chr22 lines are used.

## How train / validation / test are split

By **500 kb blocks of the chromosome**, not by window. Neighboring windows overlap, so a random split would put
almost the same sequence on both sides and the test score would be meaningless. Whole blocks go to one part, which
is also why the proportions come out uneven (45 / 19 / 13 blocks in this run) — there are not many blocks to
share out. The test set is used once, at the end.

## Results

MacBook Air M5, Metal backend, a single seed (42). 31,118 windows: 17,795 train, 8,392 validation, 4,931 test.
The network has 126,691 parameters and trains for 10 epochs in about 0.9 s per epoch.

| | accuracy |
|---|---|
| validation | 92.48% |
| **test** | **91.40%** |

Per class, on test:

| class | precision | recall | F1 |
|---|---|---|---|
| none | 0.9015 | 0.9178 | 0.9096 |
| donor | 0.9260 | 0.9297 | 0.9279 |
| acceptor | 0.9251 | 0.8934 | 0.9090 |

Donors and acceptors are never mistaken for each other: in the confusion matrix those two cells are zero. Every
error is against the decoy class, which is the hard part of the problem.

### The biology comes out of the data

The consensus by position (section 6 of the notebook) reproduces the textbook motifs — `cAG|GTaAGt` for donors,
the pyrimidine tract before `AG|` for acceptors — while the decoys show nothing beyond their central
dinucleotide. Among the non-canonical donors, the most frequent is GC (176 sites, 2.3%): the known GC-AG introns,
the usual exception to the GT-AG rule.

And the network rediscovers the same motifs on its own. These are first-layer filters after training:

```
filter 17  ttttttttcAg     the acceptor: pyrimidine tract + AG
filter 18  attaaGGTaag     the donor: GTAAG
filter 30  ccccgGtaagt     the donor again, GTAAGT
```

Nothing in the training told it what a splice site looks like; it only ever saw 400-base windows and three labels.

## Against PyTorch

Measured with the script version of this example (same network, same protocol, a slightly different random split),
on the same MacBook Air M5 on 3 December 2026; medians of 3 alternating rounds:

| | AI::Telar | PyTorch 2.15 (MPS) | Telar / PyTorch |
|---|---|---|---|
| s per epoch | 0.734 | 0.855 | 0.86 |
| inference, 7,111 windows | 85 ms | 98 ms | 0.87 |
| test accuracy, 8 seeds (mean ± sd) | 0.921 ± 0.006 | 0.920 ± 0.006 | |

Same accuracy; Telar is about 14% faster at training and at inference on this model.

## Requirements

```
cpanm PDL AI::Telar BioPerl PDL::ML::Metrics
```

and the [IPerl](https://metacpan.org/pod/Devel::IPerl) Jupyter kernel to run the notebook. The paths in it are
relative (`../data/genomics`), so it expects to be run from its own folder.
