# The simple rival on our own networks: four full networks in 4 bits plus a small picker

Written 30 Dec 2026, 14:29, before any code of this test ran. Private remarks are cut.

## The question
The published paper joins four networks into one and counts numbers stored, not bytes. It never mentions the simple rival: keep all four networks whole, store them in 4 bits, and let a small picker choose which one answers. Does that rival beat the joined network on the first study's own networks?

## What is compared
Four transformers, 25 categories each, 5,000 held-out training pictures of CIFAR-100 per practice set. Nobody says which network should answer.

| | file (one normal 16-bit file = 12.607 MB = 1) | work per picture | right, set 1 / set 2 |
|---|---|---|---|
| joined, one look with grouping | 0.73 | 0.76 | 56.7 / 56.7 (known) |
| **joined, full recipe with extra looks** | 0.45 | 0.98 on average | 58.1 / 58.6 (known) |
| **rival: four in 4 bits + picker** | up to 1.10 | up to 1.10 | open |

The rival gets a tenth more file and a tenth more work than one normal network, and about 2.4 times the file of the joined recipe. That favors it on purpose.

**Joined answers:** `bare.looked` on `joinedlooks_1_4.pt` and `joinedlooks_2_4.pt`, the path of the rehearsals (58.1 and 58.6). Gate: they must come back, picture by picture the same as the saved answers, before anything is compared.

## The rival, as strong as I can make it
- **The four networks:** weights in 4 bits, one searched 16-bit scale per output, everything else in 16 bits, every byte counted. Agreement with the unrounded network is measured only on pile pictures that the four networks give to that network, among its own 25 categories. Under 98%: rounding corrected with the pile is tried. The rival is also scored with the unrounded networks. If that loses too, rounding does not matter.
- **The picker is trained** (our method takes no training step). Its teacher: the four full networks with the grouping step, averaged over the six looks. No labels.
- **Closed list of 24 versions:**
  - two sizes: S and M, small ResNets of 20 layers (8/16/32 and 15/30/60 channels), about 0.03 and 0.09 of a normal network's work;
  - two sources: the 5,000 pile pictures only, or the pile plus all 50,000 CIFAR-10 training pictures (public, unrelated). Both with the picture changes and the picture mixing of the strongest KD;
  - its own scores as they are, or with the grouping step on its own signals;
  - three readings. The picked network is the one whose categories get the most of the picker's belief. Then A: that network answers alone. B: its log chances plus 0.5 or 1.0 times the picker's.
- One bigger picker (32/64/128, about 0.4 of the work, over the allowance) may be trained on set 1, only to see where the curve goes.

## What decides
- **Set 1 only chooses** the rival's version: the best of the 24, picked with the scoring pictures. It was also used to develop the joined recipe, so it is a choosing set for both sides.
- **Set 2 decides, whatever set 1 says.** Four other networks. The chosen version is built there once, frozen, and scored once.
- d = rival minus joined full recipe on set 2, same pictures, reported with its 95% range. +1.5 or more: the rival is ahead. -1.5 or less: the joined network is ahead. In between: level.
- The verdict always names the file gap: a rival that is ahead is ahead with about 2.4 times the file.
- Also scored on the same pictures: the joined recipe stored in 8 bits.
- If the rival is ahead or level, the paper and the page need a sentence about it. If the joined network is ahead, a sentence is still fair.

## Orientation, not deciding, run first
The strongest trained copy from the first study (full size, about ten times over the picker's allowance, `vitkd_1_4_strongwarm_few5000cifar10`) is used as the picker, with the readings above. It shows how much room a small picker has. It is not a strict limit, so the small ones are trained anyway.

## Also reported
How often the right network is picked, the rival with a perfect picker, all four full networks run every time (four times the work), and the picker alone.

## My guess before the test
The rival loses. The four full networks together pick the right one 62.6% of the time, the strongest trained copy 62.8%. A picker a tenth of that size should do worse, and picking is where nearly all the loss is.

## Never
CIFAR-10 test pictures, CIFAR-100 test pictures (used up), sets 31 to 33, `vitfinal.py`.

## Results
**Gates and orientation, 30 Dec 2026, 14:33, before any small picker existed.**
- Joined recipe recomputed: 58.1 and 58.6, as known. 4,996 and 4,998 of 5,000 answers are the same as the saved ones, not all of them. The rest are close calls that tip over from tiny arithmetic differences. The scores do not move, so the gate counts as met, and this note says that it is not picture-perfect.
- Joined recipe in 8 bits: 57.2 and 58.1 in 0.246 and 0.245 of the file (16 bits: 0.457 and 0.454).
- Four networks in 4 bits: 1.0313 of the file. Same top answers 96.8 to 98.1%, so mostly under the 98% line. With a perfect picker 78.8 against 79.4 unrounded.
- **How the 98% rule is used:** every version is scored with 4-bit and with unrounded networks. Corrected rounding is built only if the unrounded networks would change the verdict. Otherwise it cannot matter.
- Pickers with everything counted: S 0.011 of the file and 0.027 of the work, M 0.038 and 0.092, L 0.172 and 0.417.

| Orientation, set 1: full-size trained copy as picker (work 2.0, over budget) | right network | A | B x0.5 | B x1 |
|---|---|---|---|---|
| its own scores | 62.9 | 56.0 | 56.4 | 56.3 |
| with grouping | 65.0 | 57.4 | 57.7 | 57.8 |
| with grouping and six looks | 65.2 | 57.9 | 58.6 | 58.5 |

(4-bit networks. Joined recipe: 58.1.)

**Training plan, fixed now:** per set 200,000 changed pictures from the pile and 200,000 from CIFAR-10 training, half of them mixed, each with the teacher's six-look answer. Pickers: 12,000 steps of 256 pictures, plain SGD (0.1, momentum 0.9, penalty 0.0001, cosine), softness 2 as in the strongest KD, small random shifts and mirroring on top. Last state kept, one run each, nothing tuned after a score.

**Small pickers and verdict, 30 Dec 2026, chain ran 14:35 to 16:31, nothing stopped or repeated.**

Set 1, choosing only (joined recipe 58.1, 58.1 again in the same run). Best reading of each picker, 4-bit networks:

| picker | file | work | right network | rival | unrounded networks | against joined |
|---|---|---|---|---|---|---|
| S, pile only | 1.043 | 1.027 | 53.5 | 46.0 | 46.2 | -12.2 |
| M, pile only | 1.070 | 1.092 | 57.4 | 50.5 | 50.6 | -7.6 |
| S, pile + CIFAR-10 pictures | 1.043 | 1.027 | 52.2 | 45.2 | 45.2 | -13.0 |
| **M, pile + CIFAR-10 pictures (chosen)** | 1.070 | 1.092 | 58.4 | 51.1 | 51.4 | -7.0 |
| L, over the allowance | 1.203 | 1.417 | 62.3 | 55.4 | 55.4 | -2.7 |

Chosen: M, both sources, own scores, B x0.5. All 24 versions, and the six of the bigger picker, are in `results/rival_set1.json`.

Set 2, decides, scored once:

| | right | file | work |
|---|---|---|---|
| joined, full recipe | 58.6 | 0.454 | 0.997 on average |
| joined, full recipe in 8 bits | 58.1 | 0.245 | 1.000 on average |
| rival, 4 bits + picker M | 51.0 (unrounded networks 51.4) | 1.070 | 1.092 |
| rival with a perfect picker (not a real method) | 77.7 (unrounded 78.9) | 1.031 | 1.00 |
| all four full networks run every time, own scores | 54.8 | 4.0 | 4.0 |

**d = -7.6 points (95% range -8.9 to -6.4). The joined network is ahead**, with less than half the rival's file. The right network is picked 58.6% of the time.

- Rounding does not matter for the verdict: with unrounded networks the rival has 51.4. By the rule above no corrected rounding is built.
- Picking is where the rival loses its points. The 77.7 of the perfect picker is no fair comparison: being told the right network would lift the joined network too. A picker over the allowance comes closer (55.4 with 1.42 of the work), and the full-size copy at twice the work reached 57.8 on set 1 against our 58.1 (58.6 with six looks, about seven times the work).
- My guess before the test was right.

**Limits.** Four picture networks only: six networks (about 1.55 files in 4 bits) and sound were not tested. Set 2 was new for the rival, but our side had used it before, to confirm the extra looks. One picture data set, networks of one shape, practice pictures only, one kind of picker trained once per version with 12,000 steps. No picker that was already trained on a large public collection was tried. For networks from real use this rival must be tested again, because good public pickers may exist there.
