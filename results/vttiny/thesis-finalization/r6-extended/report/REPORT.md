# R6-Extended: verified unified re-evaluation

Twelve archived methods, 30 official RGB test sequences, 12590 input frames per arm. Same frozen RGB-T detector rows, RGB ReID contract, GT and TrackEval source as R6. All 372 full-precision rows checked against historical metrics. No tracking inference or retuning performed. The official test split was used for development and historical parameter selection; this is not a held-out or SOTA claim.

## Main comparison: eight baseline configurations and Final

| Method | HOTA | DetA | AssA | IDF1 | MOTA | FP | FN | IDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSORT | 34.7304 | 23.1092 | 53.5386 | 38.0921 | 23.7857 | 11250 | 125063 | 699 |
| StrongSORT (online) | 34.0290 | 20.8628 | 56.5168 | 36.9732 | 23.3774 | 5743 | 131323 | 680 |
| ByteTrack | 36.6747 | 25.0059 | 55.2684 | 40.5996 | 24.2502 | 15715 | 119803 | 659 |
| OC-SORT | 33.9111 | 21.4362 | 54.7803 | 36.6754 | 23.4375 | 7224 | 129868 | 546 |
| Deep OC-SORT | 34.6087 | 21.7460 | 56.2286 | 38.0667 | 23.8330 | 7398 | 129107 | 422 |
| ImprAsso | 35.4868 | 25.5490 | 51.0577 | 37.0541 | 25.2631 | 14182 | 118672 | 1502 |
| BoT-SORT (no ReID) | 37.8120 | 25.1772 | 58.2414 | 42.3645 | 25.7532 | 13392 | 119658 | 425 |
| BoT-SORT (RGB ReID) | 37.8608 | 25.1865 | 58.3658 | 42.4507 | 25.7593 | 13397 | 119645 | 422 |
| BG_R + W0 (0.10) | 39.0339 | 26.2414 | 59.5899 | 44.2372 | 25.6842 | 16523 | 116724 | 352 |

## Threshold controls (separate from baseline ranking)

| Method | HOTA | DetA | AssA | IDF1 | MOTA | FP | FN | IDSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BG_R (0.10) | 38.8596 | 26.0733 | 59.4330 | 44.0828 | 25.7220 | 15945 | 117234 | 352 |
| BG_R (0.075) | 39.1617 | 26.3569 | 59.7163 | 44.5939 | 25.7120 | 16875 | 116307 | 367 |
| BG_R (0.05) | 39.2564 | 26.5610 | 59.5758 | 44.7332 | 25.4322 | 18118 | 115579 | 355 |
| BG_R + W0 (0.10) | 39.0339 | 26.2414 | 59.5899 | 44.2372 | 25.6842 | 16523 | 116724 | 352 |

See CSVs for full precision, parameters, provenance and Final pairwise deltas. StrongSORT is online only; ImprAsso uses the archived legacy adapter. Interpret FP, FN, IDSW and MOTA as well as HOTA/IDF1. Do not combine threshold controls with the main ranking or infer statistical significance.
