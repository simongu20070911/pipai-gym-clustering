# Gym member segments: k-means

PiPAI individual model assignment (clustering). Simon Gu.

```sh
python -m pip install -r requirements.txt
python analyze.py
```

`analyze.py` reads `data/gym_members.csv` (330 members, averages over the last 3 months, as supplied with the assignment)
and prints every number used in the slides. It writes `results/elbow.png` (training and test spread against k),
`elbow.csv`, `centers.csv`, `segments.csv` and `assignments.csv`. `results_console.txt` is the console output of the committed run.

Method, in order:
1. 70/30 random split with seed 42: 231 training members, 99 test members.
2. Features: age, visits per month, minutes per visit, classes per month, months as a member, monthly extras spend.
   `member_id` is left out. Standard scaling fitted on the training members only.
3. k-means for k = 1 to 8 on the training members (k = 1 is the baseline). Test members are assigned to the nearest
   training center for each k, without refitting, and their spread is summed. The elbow chart shows spread per member
   so both curves share one scale; the totals are in the console output.
4. k = 4 from the elbow (both curves). Segments are named from their centers.
5. Decision: a segment gets the $10 credit if more than 2/3 of its training members spend under $20 a month
   (break-even under finance's assumptions: +$5 for each under-$20 member, −$10 for each other). `decide()` returns a
   member's segment and whether it gets the credit; applied to the new member in the brief.
6. Monthly net from the credit, member by member, for all 330 members: credit to everyone vs credit only to the chosen segments.
