# Neural OS IRQ case studies

以下案例展示隔离线程轨迹、IRQ 剪枝点与 `join()` 裁决输出。线程文本为 decode 后的原始生成片段；`join()` 只能经 attention 读取存活线程 KV 帧，不把线程文本重新注入为普通 token。

## Case 1: `logic_14`

- Task: `logic`; gold/reference: `91`
- Neural OS prediction: `91` correct=True
- single_cot_greedy correct=False; single_cot correct=True; majority_vote_3 correct=False
- Tokens: scan=8, exploration=606, join=7, total=621
- Fork entropy: 1.722; prefix length=95; joined KV memory length=666

### Thread trajectories

#### Thread 0 — completed_budget
fork token `' the'` (id 279), used=287/287, mean entropy=0.175

```text
the first count be x, the second y, and the third z.

From the problem, we have:

x = 3y + 2

z = 11 + 3y

Adding these together: x + y + z = 104

Substituting x and z: (3y + 2) + y + (11 + 3y) = 104

Combining like terms: 7y + 13 = 104

Solving for y: 7y = 91, so y = 13

Now, find x and z:

x = 3*13 + 2 = 41

z = 11 + 3*13 = 50

Total of first and third: 41 + 50 = 91
</think>

Let's break down the problem step by step.

**Given:**
- Total objects: 104
- Relationships:
  - First count (\(x\)) = \(3y + 2\)
  - Third count (\(z\)) = \(11 + 3y\)

**Let:**
- \(y\) be the second count.

**Step 1: Express \(x\) and \(z\) in terms of \(y\).**

\[
x = 3y
```

#### Thread 1 — suspended
fork token `"'s"` (id 594), used=33/202, mean entropy=0.506

```text
's denote the counts as follows:

First group: F
Second group: S
Third group: T

Given the problem, we have two equations:

1.
```

#### Thread 2 — completed_budget
fork token `'’s'` (id 748), used=286/286, mean entropy=0.121

```text
’s denote the number of objects in the first group as x, the second group as y, and the third group as z.

From the problem, we have two equations:
1. x = 3y + 2
2. z = 11 + 3y

And the total number of objects is x + y + z = 104.

Substituting the expressions for x and z into the total, we get:
(3y + 2) + y + (11 + 3y) = 104

Combining like terms:
7y + 13 = 104

Subtracting 13 from both sides:
7y = 91

Dividing both sides by 7:
y = 13

Now, substituting y = 13 back into the equations for x and z:
x = 3(13) + 2 = 41
z = 11 + 3(13) = 50

Therefore, the first and third groups combined have x + z = 41 + 50 = 91 objects.
</think>

Let's solve the problem step by step.

**Given:**
- A collection of small, medium, and large boxes totaling **104 objects**.
- The first count (let's denote it as \(
```

### IRQ events
- thread 1 suspended at generated-token offset 33: `sustained_high_entropy_no_progress`, mean entropy 0.506, redistributed 169 tokens

### `join()` adjudication

```text
Answer: \boxed{91}
```

## Case 2: `logic_30`

- Task: `logic`; gold/reference: `81`
- Neural OS prediction: `81` correct=True
- single_cot_greedy correct=False; single_cot correct=True; majority_vote_3 correct=False
- Tokens: scan=8, exploration=606, join=7, total=621
- Fork entropy: 0.000; prefix length=105; joined KV memory length=676

### Thread trajectories

#### Thread 0 — completed_budget
fork token `'1'` (id 16), used=287/287, mean entropy=0.033

```text
14 with remainder 2. 72 divided by 4 is 18 with remainder 0. 73 divided by 5 is 14 with remainder 3, 73 divided by 4 is 18 with remainder 1. 74 divided by 5 is 14 with remainder 4, 74 divided by 4 is 18 with remainder 2. 75 divided by 5 is 15 with remainder 0, 75 divided by 4 is 18 with remainder 3. 76 divided by 5 is 15 with remainder 1, 76 divided by 4 is 19 with remainder 0. 77 divided by 5 is 15 with remainder 2, 77 divided by 4 is 19 with remainder 1. 78 divided by 5 is 15 with remainder 3, 78 divided by 4 is 19 with remainder 2. 79 divided by 5 is 15 with remainder 4, 79 divided by 4 is 19 with remainder 3. 80 divided by 5 is 16 with remainder 0, 80 divided by 4 is 20 with remainder 0. 81 divided by 5 is
```

#### Thread 1 — completed_budget
fork token `'7'` (id 22), used=286/286, mean entropy=0.218

```text
72/5, which is 14.4. So the remainder is 14.4 - 14 = 0.4, which is not 1. Hmm, that can't be right. Maybe I need to approach this differently.

Wait, the problem says when N is divided by 5, the remainder is 1. So N ≡ 1 mod 5. Similarly, when N is divided by 4, the remainder is 1, so N ≡ 1 mod 4. So N is congruent to 1 modulo both 4 and 5. That means N is congruent to 1 modulo the least common multiple of 4 and 5, which is 20. So N ≡ 1 mod 20.

Now, the number N is between 72 and 89 inclusive. Let's list all numbers between 72 and 89 that are congruent to 1 modulo 20. Starting from 72, adding 20 each time: 72, 92. But 92 is beyond 89, so the only candidate is 72. However, 72 divided by 5 is 14 with a remainder of 2, not 1. So 72 doesn't satisfy the first condition.

Wait, maybe I made a mistake
```

#### Thread 2 — suspended
fork token `'0'` (id 15), used=33/202, mean entropy=0.531

```text
0.5, but I need to find N such that when divided by 5, the remainder is 1. So, N ≡ 1 mod
```

### IRQ events
- thread 2 suspended at generated-token offset 33: `sustained_high_entropy_no_progress`, mean entropy 0.531, redistributed 169 tokens

### `join()` adjudication

```text
Answer: \boxed{81}
```

## Case 3: `countdown_28`

- Task: `countdown`; gold/reference: `((6 + (10 + 2)) * 11)`
- Neural OS prediction: `11*(10 + 6 + 2)` correct=True
- single_cot_greedy correct=False; single_cot correct=False; majority_vote_3 correct=False
- Tokens: scan=8, exploration=606, join=14, total=628
- Fork entropy: 0.000; prefix length=93; joined KV memory length=696

### Thread trajectories

#### Thread 0 — completed_budget
fork token `'6'` (id 21), used=202/202, mean entropy=0.308

```text
6, 2.

First, try to get close to 198. Maybe using multiplication.

11 multiplied by 10 is 110. Then 6 multiplied by 2 is 12. If I add 110 and 12, I get 122, which is too low. If I subtract 12 from 110, that's 98. Still too low.

Perhaps 11 multiplied by (10 + 6 + 2). Let's calculate that. 10 + 6 is 16, plus 2 is 18. 11 times 18 is 198. Perfect!

So the expression would be 11*(10 + 6 + 2). 

I think that works!
</think>

To solve the Countdown puzzle using the integers [11, 10, 6, 2] exactly once each, we can create
```

#### Thread 1 — completed_budget
fork token `'2'` (id 17), used=202/202, mean entropy=0.239

```text
2, and 6.

First, try combining 10 and 11: 10 + 11 = 21.

Then, multiply 21 by 6: 21 * 6 = 126.

Subtract 2 from 126: 126 - 2 = 124.

But I need 198, so this isn't working.

Maybe try 10 * 11 = 110.

Then, 110 + 6 = 116.

Subtract 2 from 116: 116 - 2 = 114.

Still not 198.

What if I do 11 + 10 = 21.

Then, 21 * 6 = 126.

Add 2: 126 + 2 = 128.

Hmm, closer, but not
```

#### Thread 2 — completed_budget
fork token `'1'` (id 16), used=202/202, mean entropy=0.248

```text
10, 6, 2, +, -, *, /, parentheses.

First, I'll try using multiplication: 11 * 10 = 110.

Then, I'll subtract 6: 110 - 6 = 104.

Next, I'll divide by 2: 104 / 2 = 52.

Finally, I'll add the remaining 2: 52 + 2 = 54.

Hmm, that's not 198. Maybe I need to try a different approach.

What if I use division first? Let's try 11 / 6 ≈ 1.833.

Then, I'll add 10: 1.833 + 10 = 11.833.

Next, multiply by 2: 11.833 * 2 ≈ 23.666.

Finally,
```

### IRQ events
- No IRQ fired on this item; all non-EOS threads survived to `join()`.

### `join()` adjudication

```text
Answer: 11*(10 + 6 + 2)
```
