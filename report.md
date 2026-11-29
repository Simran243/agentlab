# Eval report

12 tasks x 20 seeds per cell. 95% Wilson CI in brackets.

| noise | agent | pass rate | pass@1 | pass@3 | avg steps | failures |
|---|---|---|---|---|---|---|
| 0.0 | no-recovery | 100.0% [98.4%, 100.0%] | 1.000 | 1.000 | 2.33 | {} |
| 0.0 | recovery | 100.0% [98.4%, 100.0%] | 1.000 | 1.000 | 2.33 | {} |
| 0.2 | no-recovery | 59.2% [52.9%, 65.2%] | 0.592 | 0.919 | 1.97 | {'error_budget': 85, 'wrong_answer': 13} |
| 0.2 | recovery | 91.7% [87.5%, 94.5%] | 0.917 | 0.999 | 2.77 | {'wrong_answer': 18, 'error_budget': 2} |
| 0.4 | no-recovery | 28.7% [23.4%, 34.8%] | 0.288 | 0.633 | 1.65 | {'error_budget': 131, 'wrong_answer': 40} |
| 0.4 | recovery | 74.6% [68.7%, 79.7%] | 0.746 | 0.985 | 3.12 | {'wrong_answer': 56, 'error_budget': 5} |

## Regression gate (candidate = recovery, baseline = no-recovery)

- noise 0.0: PASS (pass-rate delta -0.0%, extra steps +0.00)
- noise 0.2: PASS (pass-rate delta +32.5%, extra steps +0.80)
- noise 0.4: PASS (pass-rate delta +45.8%, extra steps +1.47)
