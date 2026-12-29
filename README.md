# First-Crossing Measurement

When it’s unclear who each clue describes, we consider all valid ways to assign clues to people. We measure when re-identification risk first arises under at least one assignment and when it holds under every assignment.

This demo tracks each episode’s candidate set using dynamic programming, while [PaCIR](https://github.com/PLASS-Lab/PaCIR) uses SAT to explore possible groupings and bipartite matching to enforce one-to-one identity assignments.

[Dynamic programming](src/fcm/frontier_dp.py) · [Exhaustive search](src/fcm/exact_oracle.py)

Related paper · [**PaCIR**](https://www.mdpi.com/2227-7390/15/1/78) · *Mathematics, 15(1), 78* · 2027.

## Demo

```bash
python -X utf8 demo.py
```

<details>
<summary>Run tests (Python 3.13)</summary>

```bash
cd src
python -m unittest discover -s ../tests
cd ..
```

</details>
