# OpsSatNet development validation

Run 20261230T180811Z on CUDA, source checked against 43224a6. Archive SHA256 12294d039ce9fc10e2b9c7e624d5d8915f6316ccf746d4752c5adcac28db4bfd.

Verified ZIP integrity, listed hashes, 60 epochs per seed and exact fit and validation membership regenerated from OPSSAT-AD v2. Recomputed metrics from saved probabilities. Local CPU inference matched all 1,595 decisions at 0.5. Maximum absolute score difference was below 0.001144.

| Seed | False alarms | Misses |
| --- | ---: | ---: |
| 42 | 5 | 5 |
| 1 | 4 | 3 |
| 7 | 3 | 3 |
| 123 | 6 | 5 |
| 2024 | 3 | 8 |

Mean and sample SD across seeds. F1 0.93030 ± 0.01877, precision 0.93508 ± 0.01879, recall 0.92615 ± 0.03153. Each run scored the same 254 normal and 65 anomalous segments.

All five models raised false alarms on CADC0892 segment 936 and CADC0894 segment 1098. All missed CADC0873 segment 453 and CADC0894 segment 1781. Inspect those traces for recurring patterns. Use separate held-out predictions to assess any rule developed from these examples.
