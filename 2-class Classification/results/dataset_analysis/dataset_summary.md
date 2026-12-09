# Dataset Summary
_Generated: 2026-12-09 08:24_

## Overview
- Total recordings: **2058**
- Unique UIDs: **2058** (maximum recordings per UID: 1)
- Duplicate UID rows: 0; duplicate recording hashes: 0
- Missing audio files: 0; audio files without metadata: 0
- Unmapped diagnosis labels: 0
- Participant note: Every UID has exactly one recording. The dataset does not contain a separate participant/speaker identifier, so it cannot be verified whether two different UIDs belong to the same person. UIDs are therefore treated as the grouping unit.

## Original diagnosis distribution
| original_diagnosis | recordings | diagnostic_group | binary_class |
| --- | --- | --- | --- |
| Control | 1140 | CONTROL | CONTROL |
| ProbableAD | 441 | ADRD | Cognitive Impairment |
| MCI | 268 | MCI | Cognitive Impairment |
| AD | 170 | ADRD | Cognitive Impairment |
| PPA | 39 | ADRD | Cognitive Impairment |

## Binary task and diagnosis mapping
Class 0 = **CONTROL**; class 1 = **Cognitive Impairment (MCI + ADRD)**. MCI, ProbableAD, AD and PPA are combined into the positive class, which is therefore not called AD/ADRD. The sub-groups (CONTROL / MCI / ADRD = ProbableAD + AD + PPA) are kept for description and to stratify the validation split only.

| normalised original label | diagnostic sub-group | binary class |
| --- | --- | --- |
| CONTROL | CONTROL | CONTROL |
| MCI | MCI | Cognitive Impairment |
| PROBABLEAD | ADRD | Cognitive Impairment |
| AD | ADRD | Cognitive Impairment |
| PPA | ADRD | Cognitive Impairment |

## Binary class distribution
| class_id | binary_class | recordings | percent |
| --- | --- | --- | --- |
| 0 | CONTROL | 1140 | 55.4 |
| 1 | Cognitive Impairment | 918 | 44.6 |

## Diagnostic sub-groups (descriptive)
| diagnostic_group | binary_class | recordings | percent |
| --- | --- | --- | --- |
| CONTROL | CONTROL | 1140 | 55.4 |
| MCI | Cognitive Impairment | 268 | 13.0 |
| ADRD | Cognitive Impairment | 650 | 31.6 |

## Demographics by class and sub-group
| group | recordings | age_mean | age_std | female_percent |
| --- | --- | --- | --- | --- |
| CONTROL | 1140 | 75.0 | 8.3 | 60.5 |
| Cognitive Impairment | 918 | 75.3 | 9.0 | 57.6 |
|   sub-group CONTROL | 1140 | 75.0 | 8.3 | 60.5 |
|   sub-group MCI | 268 | 73.1 | 10.2 | 56.7 |
|   sub-group ADRD | 650 | 76.2 | 8.4 | 58.0 |

## Language by binary class (descriptive; not a model input)
| language | CONTROL | Cognitive Impairment |
| --- | --- | --- |
| english | 944 | 711 |
| mandarin | 0 | 43 |
| spanish | 196 | 164 |

## Corpus by binary class
Some corpora contain only one class, so corpus is strongly related to the diagnosis. Corpus is therefore **not** used as a model input (it would let a model learn the recording source instead of speech characteristics).

| corpus | CONTROL | Cognitive Impairment |
| --- | --- | --- |
| baycrest | 0 | 20 |
| delaware | 30 | 51 |
| depaul | 0 | 1 |
| hopkins | 0 | 28 |
| ivanova | 196 | 164 |
| lu | 25 | 26 |
| pitt | 243 | 306 |
| vas | 36 | 64 |
| wls | 610 | 215 |
| ye | 0 | 43 |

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

Binary classes:

| partition | recordings | CONTROL | Cognitive Impairment |
| --- | --- | --- | --- |
| train | 1411 | 776 (55.0%) | 635 (45.0%) |
| val | 235 | 135 (57.4%) | 100 (42.6%) |
| test | 412 | 229 (55.6%) | 183 (44.4%) |
| total | 2058 | 1140 (55.4%) | 918 (44.6%) |

Diagnostic sub-groups:

| partition | recordings | CONTROL | MCI | ADRD |
| --- | --- | --- | --- | --- |
| train | 1411 | 776 (55.0%) | 184 (13.0%) | 451 (32.0%) |
| val | 235 | 135 (57.4%) | 33 (14.0%) | 67 (28.5%) |
| test | 412 | 229 (55.6%) | 51 (12.4%) | 132 (32.0%) |
| total | 2058 | 1140 (55.4%) | 268 (13.0%) | 650 (31.6%) |