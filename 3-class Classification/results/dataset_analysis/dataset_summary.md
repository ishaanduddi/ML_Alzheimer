# Dataset Summary
_Generated: 2026-12-09 09:02_

## Overview
- Total recordings: **2058**
- Unique UIDs: **2058** (maximum recordings per UID: 1)
- Duplicate UID rows: 0; duplicate recording hashes: 0
- Missing audio files: 0; audio files without metadata: 0
- Unmapped diagnosis labels: 0
- Participant note: Every UID has exactly one recording. The dataset does not contain a separate participant/speaker identifier, so it cannot be verified whether two different UIDs belong to the same person. UIDs are therefore treated as the grouping unit.

## Original diagnosis distribution
| original_diagnosis | recordings | final_class |
| --- | --- | --- |
| Control | 1140 | CONTROL |
| ProbableAD | 441 | ADRD |
| MCI | 268 | MCI |
| AD | 170 | ADRD |
| PPA | 39 | ADRD |

## Diagnosis mapping
ProbableAD, AD and PPA are grouped into one class, **ADRD** (Alzheimer's disease and related dementias); MCI is a separate class. The task is therefore a three-class problem: CONTROL (0), MCI (1) and ADRD (2).

| normalised original label | final class |
| --- | --- |
| CONTROL | CONTROL |
| MCI | MCI |
| PROBABLEAD | ADRD |
| AD | ADRD |
| PPA | ADRD |

## Final three-class distribution
| class_id | final_class | recordings | percent |
| --- | --- | --- | --- |
| 0 | CONTROL | 1140 | 55.4 |
| 1 | MCI | 268 | 13.0 |
| 2 | ADRD | 650 | 31.6 |

## Demographics by final class
| class | recordings | age_mean | age_std | female_percent |
| --- | --- | --- | --- | --- |
| CONTROL | 1140 | 75.0 | 8.3 | 60.5 |
| MCI | 268 | 73.1 | 10.2 | 56.7 |
| ADRD | 650 | 76.2 | 8.4 | 58.0 |

## Language by final class (descriptive; not a model input)
| language | CONTROL | MCI | ADRD |
| --- | --- | --- | --- |
| english | 944 | 135 | 576 |
| mandarin | 0 | 43 | 0 |
| spanish | 196 | 90 | 74 |

## Corpus by final class
Some corpora contain only one class, so corpus is strongly related to the diagnosis. Corpus is therefore **not** used as a model input (it would let a model learn the recording source instead of speech characteristics).

| corpus | CONTROL | MCI | ADRD |
| --- | --- | --- | --- |
| baycrest | 0 | 7 | 13 |
| delaware | 30 | 51 | 0 |
| depaul | 0 | 0 | 1 |
| hopkins | 0 | 0 | 28 |
| ivanova | 196 | 90 | 74 |
| lu | 25 | 0 | 26 |
| pitt | 243 | 42 | 264 |
| vas | 36 | 35 | 29 |
| wls | 610 | 0 | 215 |
| ye | 0 | 43 | 0 |

## Missing values
| column | missing | missing_percent |
| --- | --- | --- |
| uid | 0 | 0.0 |
| age | 0 | 0.0 |
| gender | 0 | 0.0 |
| split | 0 | 0.0 |
| hash | 0 | 0.0 |
| filesize_kb | 0 | 0.0 |
| diagnosis | 0 | 0.0 |
| race | 1906 | 92.6 |
| language | 0 | 0.0 |
| handedness | 1929 | 93.7 |
| education | 723 | 35.1 |
| corpus | 0 | 0.0 |

race, handedness and education have many missing values and are excluded from the model inputs.

## Train / validation / test partitions
Strategy: official test set kept; validation taken from official training set

| partition | recordings | CONTROL | MCI | ADRD |
| --- | --- | --- | --- | --- |
| train | 1411 | 776 (55.0%) | 184 (13.0%) | 451 (32.0%) |
| val | 235 | 135 (57.4%) | 33 (14.0%) | 67 (28.5%) |
| test | 412 | 229 (55.6%) | 51 (12.4%) | 132 (32.0%) |
| total | 2058 | 1140 (55.4%) | 268 (13.0%) | 650 (31.6%) |