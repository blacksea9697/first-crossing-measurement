# First-Crossing Measurement

Can we tell which chat is at risk of re-identification before we know who the speaker is?

When chat labels are missing, a message may fit more than one conversation. This project uses exact dynamic programming (DP) to track all valid message assignments and record when each of four risk conditions first holds.

## Two chats, five observations

Each chat has one speaker. Both start with the same five fictional candidates. A candidate must match every clue assigned to that chat. At **K = 1**, a chat is at risk when exactly one candidate remains.

| City | Born in March | Born in July |
| --- | --- | --- |
| Seoul | A | B |
| Busan | C | D, E |

| Step | Observation | First crossing |
| :---: | --- | --- |
| 1 | “I live in Seoul.” (Chat 1) | — |
| 2 | “I was born in March.” (Chat unknown) | `POSSIBLE` |
| 3 | “I live in Busan.” (Chat 2) | `CERTAIN-ANY` |
| 4 | “I was born in July.” (Chat unknown) | `C-FIXED` |
| 5 | The March birthday message is traced to Chat 1. | `C-UNION` |

At **step 2**, one assignment puts a chat at risk (`POSSIBLE`). If the March message belongs to Chat 1, only A fits. If it belongs to Chat 2, both A and C fit.

At **step 3**, every valid assignment puts at least one chat at risk (`CERTAIN-ANY`). The March message singles out A in Chat 1 or C in Chat 2, depending on its source.

### Why C-FIXED and C-UNION differ

At **step 4**, the two birth months must belong to different chats. Two assignments remain valid.

| March message | July message | Chat 1 candidates | Chat 2 candidates |
| --- | --- | --- | --- |
| Chat 1 | Chat 2 | {A} | {D, E} |
| Chat 2 | Chat 1 | {B} | {C} |

**C-FIXED** holds because Chat 1 has exactly one candidate in every valid assignment. The candidate varies across assignments, so the union of Chat 1's candidate sets is **{A, B}**.

At **step 5**, the recovered label rules out the second row. The union for Chat 1 shrinks to **{A}**. Now **C-UNION** holds because the same candidate is the only match for the same chat across all valid assignments. No new personal attribute was disclosed.

## State compression

The DP merges histories when they have identical candidate sets for every chat and agree on all retained message assignments. It keeps a count of the histories each state represents.

The table shows **valid histories → DP states** at the final step of each example.

| Strategy | Birth months | Four clues | Ten neutral clues |
| --- | ---: | ---: | ---: |
| `retain_all` | 1 → 1 | 8 → 8 | 1,024 → 1,024 |
| `oracle_future_links` | 1 → 1 | 8 → 4 | 1,024 → 1 |
| `certified_closure` | 1 → 1 | 8 → 4 | 1,024 → 1 |

- **Birth months.** The recovered label rules out one of two histories. No states merge.
- **Four clues.** Five of eight histories leave only B in both chats. Merging those five leaves four states.
- **Ten neutral clues.** Each clue can go to either chat and leaves every candidate in play. All 2¹⁰ histories can share a single state.

`retain_all` keeps every assignment. The offline baseline `oracle_future_links` looks ahead at future constraints. `certified_closure` drops an assignment only with a guarantee that no later constraint will refer to it.

## Relation to PaCIR

[PaCIR](https://github.com/PLASS-Lab/PaCIR) considers different ways of grouping clues by subject and uses SAT and bipartite matching to assess re-identification risk under each valid grouping.

First-Crossing considers different ways of assigning messages to a fixed set of chats. It maintains candidate sets independently for each chat and uses dynamic programming to measure when each of four risk conditions first holds. At K = 1, it distinguishes knowing which chat is at risk (`C-FIXED`) from knowing who its speaker is (`C-UNION`).

## Run the demo

The [demo](demo.py) checks all three DP strategies against exhaustive search at each of the 19 steps across the three examples and compares all four first-crossing times.

```bash
python -X utf8 demo.py
```

## Run the tests

```bash
cd src
python -m unittest discover -s ../tests
cd ..
```

[Dynamic programming](src/fcm/frontier_dp.py) · [Exhaustive search](src/fcm/exact_oracle.py) · [Model](src/fcm/model.py)
