# Kết quả bước 3

| run | contract | mode | pass^1 | pass^k | format | prompt tok/call | tok/solved | label |
|---|---|---|---|---|---|---|---|---|
| base-tool-zero | tool | zero | 0.31 | 0.25 | 1.00 | 941 | 5449 | live |
| base-tool-few | tool | few | 0.42 | 0.42 | 1.00 | 1908 | 9286 | live |
| base-sql-few | sql | few | 0.36 | 0.33 | 0.72 | 470 | 1406 | live |
| adapted-tool-zero | tool | zero | 0.97 | 0.92 | 1.00 | 1020 | 2883 | live |
| adapted-sql-few | sql | few | 0.61 | 0.58 | 1.00 | 470 | 837 | live |

```json
{
 "trained_contract": "tool",
 "best_base_prompt": "few",
 "k": 3,
 "batch_size": 4,
 "runs": [
  "base-tool-zero",
  "base-tool-few",
  "base-sql-few",
  "adapted-tool-zero",
  "adapted-sql-few"
 ],
 "pass_k": {
  "base_best": 0.4167,
  "adapted": 0.9167
 },
 "tokens_per_solved": {
  "base_best": 9286,
  "adapted": 2883
 },
 "regression": {
  "contract": "sql",
  "base": 0.3333,
  "adapted": 0.5833,
  "delta": 0.25
 }
}
```
