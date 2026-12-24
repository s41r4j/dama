# G2: DAMA v1 minus full context, LME holdout

- questions read (full): 272 of 272; empty answers: 0
- DAMA 77.8, full 69.7 (same questions)
- DAMA - full: +8.1 [+2.9, +13.2] (95%, paired bootstrap 10,000, seed 0)
- **G2: PASS**

- tokens read: DAMA median 1493, full median 103191
- seconds per question (full): median 725

| type | n | DAMA | full | DAMA - full [95%] |
|---|---|---|---|---|
| multi-session | 109 | 71.6 | 55.5 | +16.1 [+6.4, +25.7] |
| single-session-assistant | 36 | 91.7 | 93.1 | -1.4 [-11.1, +8.3] |
| single-session-preference | 10 | 30.0 | 30.0 | +0.0 [-25.0, +20.0] |
| single-session-user | 47 | 92.6 | 88.3 | +4.3 [-5.3, +14.9] |
| temporal-reasoning | 70 | 77.1 | 72.9 | +4.3 [-3.6, +12.9] |
