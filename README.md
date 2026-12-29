# First-Crossing Measurement

An exact dynamic programming algorithm for tracking re-identification risk across conversations with uncertain message assignments.

When messages lose their chat labels, several assignments may fit the available evidence. When can a privacy monitor tell which conversation is at risk?

## Three first-crossing conditions

| Condition | Meaning |
| --- | --- |
| `POSSIBLE` | At least one valid assignment puts a conversation at risk. |
| `CERTAIN-ANY` | Every valid assignment puts at least one conversation at risk. |
| `C-FIXED` | The same conversation is at risk in every valid assignment. |

The algorithm records the first step at which each condition holds. In `C-FIXED`, the conversation is fixed. The remaining candidate can still vary across assignments.

## Two chats, four clues

Both chats start with the same three candidates, A, B and C. A candidate must match every clue assigned to that chat. At **K = 1**, a chat is at risk when only one candidate remains.

| Step | Matches | Source |
| --- | --- | --- |
| 1 | {A, B} | Unknown |
| 2 | {B, C} | Unknown |
| 3 | {B} | Unknown |
| 4 | {B} | Chat 1 |

| Condition | 1 | 2 | 3 | 4 |
| --- | :---: | :---: | :---: | :---: |
| `POSSIBLE` | — | ✓ | ✓ | ✓ |
| `CERTAIN-ANY` | — | — | ✓ | ✓ |
| `C-FIXED` | — | — | — | ✓ |

At step 2, only B fits if both clues came from the same chat. At step 3, only B matches the new clue, so at least one chat is at risk regardless of its source. At step 4, the source label confirms that Chat 1 is at risk.

If the fourth message also loses its label, the first two crossing times stay the same, but `C-FIXED` is never reached.

## State compression

The dynamic program stores the remaining candidates for each chat and any earlier assignments that could still affect future constraints. It merges histories with identical states and keeps a count of how many histories each state represents.

In the four-clue example, no later constraint refers back to an earlier clue. Eight valid assignment histories reduce to four final states. Five of those histories leave only B in both chats.

| Chat 1 | Chat 2 | Histories |
| --- | --- | ---: |
| {B} | {A, B, C} | 1 |
| {B} | {A, B} | 1 |
| {B} | {B, C} | 1 |
| {B} | {B} | 5 |
| | **Total** | **8** |

The implementation supports three strategies for retaining earlier assignments.

- `retain_all` keeps every assignment.
- `oracle_future_links` uses knowledge of future constraints as an offline baseline.
- `certified_closure` discards assignments once they are guaranteed to have no future references.

## Validation

The demo checks all three strategies against exhaustive search at every step and compares the first crossing time of each condition.

| Example | Histories | DP states |
| --- | ---: | ---: |
| Four clues | 8 | 4 |
| Ten interchangeable clues | 1,024 | 1 |

These are final counts in `certified_closure` mode. In the ten-clue example, each clue can go to either chat and leaves all candidates in play.

## Relation to PaCIR

[PaCIR](https://github.com/PLASS-Lab/PaCIR) uses SAT and one-to-one candidate matching to determine when re-identification risk first becomes possible or certain. First-Crossing tracks a fixed set of chats, allows the same candidate to appear in different chats, and also measures when a specific chat is at risk across all valid assignments.

## Run the demo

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
