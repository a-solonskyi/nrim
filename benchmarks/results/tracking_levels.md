Environment: opencv 5.1.0, numpy 2.5.5, python 3.13.3, arm64

| scenario | level | tracking into skipped frames | frames tracked | gaze mapped [%] | gaze err median [ref px] | gaze err p95 [ref px] | gaze err max [ref px] | seconds per frame | of which tracking [s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 5 | False | 0 | 94.88 | 0.23 | 1.12 | 1.51 | 0.05 | 0.0 |
| baseline | 2 | False | 0 | 94.05 | 0.83 | 2.22 | 3.65 | 0.01 | 0.0 |
| baseline | 2 | True | 148 | 94.05 | 0.31 | 1.63 | 2.8 | 0.02 | 3.15 |
| baseline | 3 | False | 0 | 94.46 | 0.42 | 1.64 | 2.35 | 0.02 | 0.0 |
| baseline | 3 | True | 112 | 94.46 | 0.28 | 1.58 | 2.11 | 0.03 | 3.28 |
| fast_motion | 5 | False | 0 | 94.88 | 0.65 | 1.49 | 2.52 | 0.05 | 0.0 |
| fast_motion | 2 | False | 0 | 94.05 | 3.39 | 9.31 | 13.03 | 0.01 | 0.0 |
| fast_motion | 2 | True | 98 | 94.05 | 0.92 | 7.59 | 13.03 | 0.02 | 3.09 |
| fast_motion | 3 | False | 0 | 94.46 | 1.71 | 4.27 | 5.91 | 0.02 | 0.0 |
| fast_motion | 3 | True | 84 | 94.46 | 0.76 | 2.91 | 4.72 | 0.03 | 3.36 |
| far_small | 5 | False | 0 | 94.11 | 0.9 | 3.52 | 8.81 | 0.04 | 0.0 |
| far_small | 2 | False | 0 | 83.33 | 2.4 | 5.72 | 7.64 | 0.01 | 0.0 |
| far_small | 2 | True | 6 | 83.33 | 2.21 | 5.69 | 7.64 | 0.02 | 2.16 |
| far_small | 3 | False | 0 | 81.67 | 1.72 | 3.64 | 6.41 | 0.01 | 0.0 |
| far_small | 3 | True | 11 | 81.67 | 1.59 | 3.64 | 6.41 | 0.02 | 2.63 |
| head_turns | 5 | False | 0 | 91.73 | 0.32 | 5.6 | 29.36 | 0.06 | 0.0 |
| head_turns | 2 | False | 0 | 89.29 | 1.34 | 40.3 | 87.3 | 0.01 | 0.0 |
| head_turns | 2 | True | 136 | 90.06 | 0.43 | 32.46 | 87.3 | 0.03 | 3.67 |
| head_turns | 3 | False | 0 | 89.7 | 0.7 | 17.78 | 54.02 | 0.02 | 0.0 |
| head_turns | 3 | True | 106 | 89.7 | 0.41 | 9.97 | 54.02 | 0.03 | 3.57 |
