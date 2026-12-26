# OP3 audit

535 runs, cleaning script v4, 240 trading days per year.

| Quality | Runs | Meaning |
|---|---|---|
| complete | 461 | every tick from 2 to 299 is usable |
| minor_gaps | 65 | 1 to 5 ticks lost |
| incomplete | 9 | leave out of training |

- Usable ticks: 158,123
- Repeated samples dropped: 17,152
- Samples whose tick changed midway: 198
- API errors: 0
- Ticks between a news stamp and the news being visible: 0 (533 items), 1 (3177 items)
- Option rows with a reliable implied vol: 1,334,551 of 1,587,040
- Option rows breaking put-call parity: 0
- Late-week implied vol / announced vol (should be near 1): 1.000
- Same case recorded twice: none

## Runs to know about

| Started | Run | Quality | Usable ticks | Missing ticks | Changed midway | Notes |
|---|---|---|---|---|---|---|
| 20261219_205707Z | af8adee8 | incomplete | 42 | 258 ticks | 0 | - |
| 20261219_212305Z | 79305d83 | minor_gaps | 298 | - | 2 | - |
| 20261219_212908Z | 3cd40555 | incomplete | 70 | 228 ticks | 0 | - |
| 20261219_214116Z | 4ab90bd1 | minor_gaps | 297 | - | 2 | - |
| 20261219_215927Z | 294e89ba | minor_gaps | 296 | - | 3 | - |
| 20261219_224154Z | 5d3e8a70 | minor_gaps | 298 | - | 2 | - |
| 20261219_224757Z | e099acba | minor_gaps | 296 | 173 | 3 | - |
| 20261219_225402Z | 1582925b | minor_gaps | 298 | - | 2 | - |
| 20261219_230005Z | 19bfa00a | minor_gaps | 297 | 284 | 1 | - |
| 20261219_230609Z | 4d288533 | minor_gaps | 296 | - | 2 | - |
| 20261220_004911Z | 044b75e2 | minor_gaps | 297 | - | 1 | - |
| 20261220_012533Z | e66a5c88 | minor_gaps | 297 | 34 | 0 | - |
| 20261220_013740Z | 01165998 | minor_gaps | 297 | - | 2 | - |
| 20261220_022006Z | f5cb4c3e | minor_gaps | 297 | 177 | 1 | - |
| 20261220_022610Z | 3cf695c3 | minor_gaps | 298 | - | 2 | - |
| 20261220_024422Z | 7f89dffc | minor_gaps | 296 | 0,4 | 3 | - |
| 20261220_025629Z | 1d1b6e35 | minor_gaps | 298 | - | 3 | - |
| 20261220_032647Z | 3a3a7113 | incomplete | 95 | 203 ticks | 0 | file cut off |
| 20261220_033711Z | 358537d3 | incomplete | 41 | 259 ticks | 0 | - |
| 20261220_035101Z | 7280c132 | minor_gaps | 298 | 220 | 1 | - |
| 20261220_040913Z | a37ff676 | minor_gaps | 298 | - | 2 | - |
| 20261220_041516Z | 5bdd16cb | minor_gaps | 297 | - | 2 | - |
| 20261220_052156Z | 48a21718 | minor_gaps | 297 | - | 2 | - |
| 20261220_053404Z | 0dee853d | minor_gaps | 296 | - | 2 | - |
| 20261220_064045Z | 46698499 | minor_gaps | 297 | - | 1 | - |
| 20261220_075934Z | 4c070889 | minor_gaps | 298 | - | 2 | - |
| 20261220_081140Z | 5edce818 | incomplete | 150 | 148 ticks | 0 | - |
| 20261220_223421Z | 4c83e6f5 | incomplete | 132 | 168 ticks | 0 | - |
| 20261220_224340Z | 57e97f1e | minor_gaps | 297 | 236 | 1 | - |
| 20261220_232605Z | 048af743 | minor_gaps | 297 | 87 | 1 | - |
| 20261220_235019Z | 2ce68096 | minor_gaps | 297 | 109 | 2 | - |
| 20261221_000227Z | 5fddd6fd | minor_gaps | 295 | 79 | 3 | - |
| 20261221_025207Z | 61162998 | minor_gaps | 295 | - | 4 | - |
| 20261221_032830Z | 9e45ec96 | minor_gaps | 298 | - | 1 | - |
| 20261221_041700Z | edfdc2b4 | minor_gaps | 298 | - | 2 | - |
| 20261221_054755Z | fbf4a077 | minor_gaps | 297 | - | 1 | - |
| 20261221_064831Z | 8ba8cac2 | minor_gaps | 296 | - | 4 | - |
| 20261221_071850Z | 557ff7e7 | minor_gaps | 296 | 146 | 4 | - |
| 20261221_073058Z | 79eda10d | minor_gaps | 297 | - | 3 | - |
| 20261221_073702Z | 512f84e4 | incomplete | 247 | 51 ticks | 1 | - |
| 20261221_183107Z | 6fa7812b | minor_gaps | 298 | 265 | 1 | - |
| 20261221_185522Z | cee99fab | minor_gaps | 298 | - | 1 | - |
| 20261221_194352Z | 31b3c3d8 | minor_gaps | 295 | 135 | 3 | - |
| 20261221_200807Z | c32c4cb6 | minor_gaps | 297 | 0 | 2 | - |
| 20261221_203825Z | 40d0606a | minor_gaps | 298 | 213 | 1 | - |
| 20261221_210845Z | 9da7e9fe | minor_gaps | 298 | - | 1 | - |
| 20261221_212053Z | e0b70d26 | minor_gaps | 296 | 26 | 3 | - |
| 20261221_213905Z | 37b0e0b1 | minor_gaps | 297 | - | 2 | - |
| 20261221_215717Z | f3dc45c7 | minor_gaps | 298 | 286 | 1 | - |
| 20261221_220926Z | dfcdfcfd | minor_gaps | 297 | - | 2 | - |
| 20261221_223950Z | 99bce8d4 | minor_gaps | 298 | - | 2 | - |
| 20261221_225158Z | ebc95ebf | complete | 299 | - | 0 | positions held while recording |
| 20261221_225801Z | 7310111c | minor_gaps | 297 | 295 | 0 | - |
| 20261221_231218Z | e950135a | incomplete | 172 | 128 ticks | 0 | - |
| 20261221_231613Z | b185fb3d | minor_gaps | 298 | - | 2 | - |
| 20261222_001049Z | b131b5ea | minor_gaps | 297 | 75,171 | 0 | - |
| 20261222_010529Z | d0583434 | minor_gaps | 298 | - | 2 | - |
| 20261222_014153Z | 5d76e17b | minor_gaps | 296 | 17 | 3 | - |
| 20261222_014758Z | 51cc4167 | minor_gaps | 297 | - | 3 | - |
| 20261222_020610Z | a8550100 | minor_gaps | 297 | 97 | 1 | - |
| 20261222_023026Z | 95f7cb99 | minor_gaps | 294 | 160 | 4 | - |
| 20261222_024234Z | 62b1819a | minor_gaps | 297 | - | 2 | - |
| 20261222_024838Z | 2d127d6b | minor_gaps | 297 | 60 | 3 | - |
| 20261222_031254Z | fa102482 | minor_gaps | 297 | - | 1 | - |
| 20261222_040127Z | 521813db | minor_gaps | 297 | 0 | 3 | - |
| 20261222_041939Z | f54dac67 | minor_gaps | 298 | 287 | 1 | - |
| 20261222_043751Z | 31c5654a | minor_gaps | 295 | - | 4 | - |
| 20261222_045602Z | f5930c9e | minor_gaps | 297 | - | 1 | - |
| 20261222_052019Z | 1da10851 | minor_gaps | 297 | - | 3 | - |
| 20261222_052624Z | d93b9fee | minor_gaps | 298 | - | 3 | - |
| 20261222_054437Z | 5732042a | minor_gaps | 296 | 250 | 3 | - |
| 20261222_055041Z | 2b673df4 | minor_gaps | 297 | 98,226 | 3 | - |
| 20261222_055645Z | ca2c56ec | minor_gaps | 297 | - | 3 | - |
| 20261222_063309Z | 9f8dd03c | minor_gaps | 296 | 106 | 3 | - |
| 20261222_071536Z | b9fc43d3 | incomplete | 187 | 111 ticks | 0 | - |
