# First-Crossing Measurement

When messages lose their chat labels, how soon can the clues identify a speaker? This project tracks the first point at which identification becomes possible, certain in at least one chat, or certain in a specific chat.

## Two chats, four clues

Each chat starts with three possible speakers, A, B and C. A candidate must match every clue assigned to that chat. At **K = 1**, a chat is at risk when only one candidate remains.

| Clue | Matching candidates | Source chat | First crossing |
| --- | --- | --- | --- |
| 1 | {A, B} | Unknown | None |
| 2 | {B, C} | Unknown | **POSSIBLE** |
| 3 | {B} | Unknown | **CERTAIN-ANY** |
| 4 | {B} | Chat 1 | **C-FIXED** |

- **Clue 2.** If both clues came from the same chat, only B fits. If they came from different chats, each still has two candidates.
- **Clue 3.** Only B fits this clue, so every valid assignment puts at least one chat at risk. Which chat depends on the assignment.
- **Clue 4.** This clue belongs to Chat 1, so only B fits that chat in every valid assignment. “Fixed” refers to the chat. In general, the remaining candidate can vary across assignments.

## How it works

The dynamic program merges histories when they leave the same candidates in each chat and agree on all retained clue assignments. In this example, no later constraint refers back to an earlier clue, so the `certified_closure` mode can represent eight valid assignments with four final states. The demo checks every step and all three crossing times against exhaustive search.

[Dynamic programming](src/fcm/frontier_dp.py) · [Exhaustive search](src/fcm/exact_oracle.py)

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
