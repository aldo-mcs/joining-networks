# What counts as an opening (written before any result)

December 24, 2026. This is practice work. It is not the exam, MARKS.md is not locked,
and the CIFAR-100, CIFAR-10 and 20 Newsgroups test sets stay unopened. Scores use 10% of
the training data, held out. (The rival check uses held-out CIFAR-10 training data too.)

A source of loss is an opening only if all four hold:

1. It costs at least 3 points, and more than the spread between pairs.
2. It shows up in both pictures and text.
3. A control shows the lost points can be won back, with no labels and no gradient steps,
   inside one network's storage and work.
4. A search finds nobody who has published that fix for networks that started separately
   and learned different categories.

It does not count if the trimmed pair avoids the loss for free.

## Checks that must pass before any conclusion

- Rival check: KF-Linear, label-free, CIFAR-10 5 + 5, 400 pictures from the first
  network's categories. Published 78.6, needed within 4 points. Both together: published
  80.2, needed within 4 points.
- A network joined with a shuffled copy of itself loses about 0.
- A join at double width matches both networks run together.

## Known already, so not an opening by itself

Late layers are the hard part. ZipIt reports CIFAR-100 50 + 50: 73.5 for both networks,
70.2 with 13 of 20 layers joined, 54.9 with all 20.

The steps depend on their order, so the drops are not independent causes.

## Second question, written before running it

After three text pairs, and before any picture result: at equal storage, a joined network
of width n gives each of k networks about n/k units. Trimmed networks kept apart get about
n/sqrt(k) units each, because no storage goes to cross links.

Prediction: the lead of trimming over joining grows with k. Test on text with k = 2, 4 and
10 networks (10, 5 and 2 categories each), 3 seeds, and later on pictures with k = 2 and 5.
It fails if the lead at the largest k is not at least 3 points above the lead at k = 2, on
average, or if fewer than 3 of 3 seeds agree in direction. Joined means the better of
grouped units (KF) and top units with refitted links.

Also recorded: the "whose input is it" fix failed on text. A directly solved owner score
did not beat raw scores in any of the 3 pairs for the two full networks.

## Rivals added before the k = 10 text results and any picture result

After a reviewer's note. "Joined" now means the best of: KF, top units with refitted
links, neuron matching then averaging, and ZipIt. The last two get their signal strength
corrected afterwards (REPAIR), which helps them. Plain averaging and SLERP are floors.
Also reported: all full networks stored at 8/k bits each, which matches storage but costs
k times the work. Task Arithmetic, TIES and DARE need a shared parent network, and these
networks have none. The pass mark is unchanged.

---

## Second track, written 24 Dec 2026 at 22:30, before any method below was run

**First prediction, closed as failed.** Trimming's lead over joining does not grow with the number of networks on text
(average lead with the networks' own texts: 1.9 at k=2, 3.0 at k=4, 1.6 at k=10). Neuron matching and ZipIt were not run at k=10.
They could only have made the k=10 lead smaller.

**Question.** Ten networks score about 94% when told which one should answer and about 34% when not. How much of that can be won
back by direct calculation, and does it survive inside one normal network's size and work?

**What a method may use.** The frozen networks, and one pile of fresh unlabeled inputs that no network trained on. The pile is mixed.
No labels, and no tags saying which network's categories an input belongs to: with 10 networks and 2 categories each, a tag is almost
a label. Anything that uses tags is a separate row, never the main result. No gradient steps. If a method assumes the categories are
equally common in the pile, that is stated, and it is also tested on an uneven pile.

**Ceilings, never methods.** One network trained on everything. A direct solve with true labels.

**Pass mark.** All of these, at k=10:
1. Inside one normal network's storage AND work, every added weight counted, it beats the best existing label-free method given the same
   inputs and the same budget by at least 5 points on average, on pictures AND text.
2. It wins on 3 of 3 fresh runs (seeds 11, 12, 13). Those seeds are used once, after everything is fixed. Seeds 1 to 3 are for trying things.
3. On pictures, the same method fed raw inputs in place of the networks' signals is at least 5 points worse. Otherwise the
   networks are not doing the work.
4. A search finds no published method that already does it.

Rounding all networks to few bits is reported beside the main result. It has equal storage but k times the work.
If the mark is missed, the report says so.

---

## Third track, written 24 Dec 2026 at 23:55, before the limit test was run

**Main score from here on: nobody says which network should answer.** "Told" is always printed beside it. Packing is only the part that makes
the result fit. The second track's pass mark (four points above) is unchanged and still decides whether anything counts as an opening.

**The limit test.** Is the information needed to tell networks apart missing from frozen networks that never saw each other's categories,
or is it there and not being read? Readers with true labels are measuring tools, never methods.
- Gap = (one network trained on everything) minus (best label-free score so far), same split, same held-out inputs.
- "There": some reader with true labels on the frozen networks closes at least half of the gap, AND beats by at least 5 points each of these
  given the same labels: the same reader on untrained networks of the same shape, the same reader on raw inputs, and (pictures) a fresh network
  trained on those labels alone.
- "Missing": no reader closes half of the gap, even with every label we have.
- "There, but the networks add nothing": half the gap closes, but a control does as well.
- Every reader is a lower limit on what is there. "Missing" can only mean "not found by these readers", and the report must say so.
- Reported by number of labels per category, since a reader that needs many labels says something different from one that needs few.
Pictures seeds 1 and 2, text seeds 1 to 3. These are trial seeds.

---

## Sound added, written 25 Dec 2026 at 01:20, before any sound was opened

Aldo approved the download of Speech Commands v0.02 (spoken words, Hugging Face storage, CC BY 4.0). Only the training and validation parts are fetched. The test part is not downloaded.
**Why:** on 20 Newsgroups, untrained networks and raw text read ownership as well as the trained networks, so text cannot show whether the networks matter.
**Text is not dropped.** Its result stays in every report as a miss. Whether sound may stand in for text in the pass mark is Aldo's decision, and it is open until he answers.
**Fixed now:**
- 35 words. Ten networks with 3 words each use 30 of them, drawn at random by the trial's seed. The other 5 are left out.
- Input: 32 x 32 log-mel picture of one second, one channel copied to three, so the same VGG11, counting function and joining code run unchanged. Nothing is tuned for sound.
- The pile is capped at 5,000 clips, as for pictures.
- Training part: 80% trains the networks, 10% unlabeled pile, 10% held out, split by SPEAKER, so no voice is in two parts. The validation part is kept for the final confirmation only.
- 70 epochs instead of 100, so the total number of training steps matches the pictures.
- Same training recipe as the pictures, but flips and color changes make no sense for sound: only time shifts and level changes. CutMix stays.
- First gate, before any joining: with the same labels, a reader on the trained networks must beat untrained networks and raw input by at least 5 points. If it fails, sound is no better than text.
- The method's settings are the ones already chosen on pictures. The ownership sign is tried twice: carried over from pictures unchanged, and learned on another sound trial.

**Pass mark changed with Aldo's yes, 25 Dec 2026, before any sound network was trained or scored.** Asked: "If sound passes its first check, can it take text's place in the pass mark?" Answer: "Yes".
So the mark now reads "on pictures AND sound", if sound passes its first gate. If sound fails the gate, text stays in the mark and the method cannot pass. Text stays in every report as a miss.
Everything else is unchanged: at least 5 points over the best existing label-free method at the same size, work and inputs, on average, and 3 of 3 fresh runs, seeds 11 to 13, used once.
"Best existing" is taken as the best of: published mixture, its ridge, evened out, raw, each on my squeezed networks and on evenly trimmed ones, plus joined networks.

**Rule for collapsed controls, written 25 Dec 2026, before any rerun.** The trial 2 control (a new network trained on the 5,000 labels alone) scored 1.0, which is chance. A collapsed network says nothing about
what 5,000 labels can teach, so 1.0 is not used, even though a low control would favor "there". Rerun with the next seed, same recipe. A run counts as collapsed only if it is at chance on its OWN training
pictures; the held-out score plays no part. At most 3 tries, the first that did not collapse is the score, and every collapse is reported. The same rule holds for every network trained in this study.

**How pass mark 3 (raw inputs) is read, written 25 Dec 2026 at 02:00, before it was run.** "The same method fed raw inputs in place of the networks' signals" can mean two things. Both are reported:
- Easy for me: the final reader sees only raw inputs. The networks are used only to guess answers for the pile.
- Hard for me: the networks' own answers stay, evened out and fused as in my method, and raw inputs replace only the averages (and spread) of the layers.
**The hard one counts.** My method must beat it by at least 5 points on average on pictures.

**Which version of my method counts, written 25 Dec 2026 at 02:18.** The build prompt's main level allows unlabeled inputs and direct calculations only: no labels, no gradient steps. The ownership sign was learned with
labels and gradient steps on practice networks. So the version with NO labels anywhere (mode "nolabels") is the one judged against the pass mark. The version with the sign is a side result, always marked as such.
This makes my own headline lower (trial average 42.5 instead of 43.3).

**Clues in the networks' own weights (Aldo's idea too), written 25 Dec 2026 at 03:02, before any was computed.**
- Reason to expect it: with gradient training and weight decay, a layer's weights are pulled into the directions of that network's own training inputs. So its own kind of input should pass through them more strongly.
- Clues, all direct calculations, no labels, the same list for pictures and sound: per layer, how strongly the input passes (gain), the share of the input inside the weights' main directions, the share that comes out positive;
  at the head, the best match to a category's weights, its lead over the second, and the share of the last signal inside the head's directions.
- Measured first with labels (a measuring tool): how well each clue alone tells a network's own inputs from the others', next to the best clue already in use, and next to the SAME clues on untrained networks.
- How they are combined without labels: one short list of shared numbers, the same for all ten networks, solved directly against my own cross-fitted guesses. No practice networks, no gradient steps.
- Bar: kept only if the final score rises on BOTH picture trials and does not fall on sound trial 1. One pass, no second round of tuning.

**Notes from a reviewer, taken up 25 Dec 2026 at 03:31, written before the runs.**
1. Every-layer reading inside ONE network, on the trial networks already squeezed by need. The published settings (128 directions, softness 4) are reported on their own line; settings picked on the trials are marked "picked". All of the reading counts in size and work.
2. If much is lost in the squeeze: also protect the parts that show which network should answer, using unlabeled inputs only.
3. Layer weights from the networks' own weights (how far each layer's directions are from random) against equal weighting. Kept only if better on both picture trials and not worse on sound 1. One try.
The fresh networks stay unused until 1 is settled. Sound trial 2 is scored once, after one rule is chosen on pictures 1, pictures 2 and sound 1.

**The one rule, fixed 25 Dec 2026 at 03:46, before sound trial 2 is scored with it.** Same for pictures and sound, no labels anywhere.
1. First guess for every pile input: half each network's log answer within its own categories, half the probability from the published mixture (PACIL's, with credit) fed the averages of EVERY layer of the ten full networks (256 directions, softness 4, raw start).
2. One cross-fitted joint round over every layer (strength .3, weight 2), evened out halfway.
3. Squeeze by need, 2,500 pile inputs. 4. One plain final layer that hears every layer's averages and spread, solved directly against those guesses, plus the networks' own answers (weight 2), evened out halfway.
Every number above was picked on pictures 1, pictures 2 and sound 1 WITH their labels as the measure. Sound 2 is scored once with this rule, whatever it shows.
**Rivals:** the published method on last-layer signals as in its paper, at its own settings and at the settings that did best on the trials; the best of all of them counts. The published method fed every layer is not a published method;
it is shown on its own line, because it tells how much of my result comes from reading every layer and how much from the rest of my rule.

**Work through the morning of 25 Dec 2026.** Written 03:50. [private remark cut]
- The mark, the scope, the misses and the one-time rule for fresh networks stay as they are.
- Every NEW idea gets its own bar written before its test, and its own unused networks for a final check (seeds 11 to 13 for the rule fixed at 03:46, seeds 21 to 23 for whatever comes after it), so that trying more cannot turn luck into a result.

**New idea A, a reader that is not a straight line, written 25 Dec 2026 at 03:57, before the test.** Who owns an input may show in how strongly groups of signals fire together, which one plain layer cannot see.
Test: the same signals, the same guesses, read through a curved comparison between inputs (cosine and distance based), against the plain reader. Bar to go on: at least 1 point better than the plain reader on BOTH picture trials with my label-free
guesses, and not worse on sound 1. Only then is it built to fit one network's size and work.

**New idea B, trust signals by how much their own network uses them, written 25 Dec 2026 at about 03:53, before the test (its results came at 03:57; I first wrote 04:03 here, a wrong guess of the time).** 27,520 signals and 5,000 inputs: the reader's brake treats every signal alike after standardizing. Instead, each signal's say is set before any fit:
by its natural size, by the strength of its outgoing weights (weights only), or by both. Same for pictures and sound, no labels. Bar to go on: at least 1 point better than equal trust on BOTH picture trials with my label-free guesses, and not worse on sound 1.
Many variants are looked at, so whatever is picked is confirmed on networks 21 to 23, never on these.

**New idea C, let the others be the judge, written 25 Dec 2026 at about 11:18, before the test (its results came at 11:21; I first wrote 11:25 here, a wrong guess of the time).** 96% of my wrong guesses name the wrong network, and more rounds slide back. A likely cause: a guess for network i comes from network i's own signals, and the joint reader may use those same signals,
so it can copy the mistake instead of checking it. Fix: network i's categories are read ONLY from the other nine networks' signals. Its own say comes in once, as its own answers.
No labels, no gradient steps, the same for pictures and sound, and it costs less work than now. Bar to go on: at least 1 point better than the present rule on BOTH picture trials and not worse on sound 1. Rounds 1 to 4 are shown; if it works, rounds should stop sliding back.
Whatever is picked is confirmed on networks 21 to 23 only.

**Which rows are read on sound trial 2, written 25 Dec 2026 before that run started (pictures 1 was running).** Sound 2 has had no setting chosen on it for this rule, so it gets one reading, and the rows are named now:
- Mine: "ONE NETWORK, MINE".
- The rival that decides the lead: the published method on the last layer at the setting that won on sound 1 inside one network, "last layer, 20 2 raw, ridge". Its own settings, "last layer, 128 4 raw", are shown beside it. The best of all its last-layer rows is also shown, since that is the hardest reading for me.
- Reading every layer: "EVERY layer, 128 4 raw, ridge" (the published settings).
**When the 03:46 rule goes to fresh networks 11 to 13.** Only if its one-network lead on the trials is at least 5 points on average on pictures and on sound. If not, the rule is written down as failed on the trials, and the fresh networks stay unused for a method that clears the mark there.

**Three checks for after the queue, written 25 Dec 2026 before any of them was run.**
1. Pictures, how right do the guesses have to be? True labels with random mistakes, 43, 50, 60 and 70% right, both picture trials, same reader. Read off what gives the best rival + 5. A measurement, not a method.
2. Every new picture idea must first raise the TRUE-label score of the reader by at least 2 points on both picture trials. If it does not, it is dropped without a label-free test. First in line: the 56 signs per network as extra signals.
3. Sound's last step: my guesses are 88 right on the pile but the final answer is 85.0. Same guesses, three finals: as now, the reader alone, the reader plus each network's answer within its own categories. All at strength .3, all three trials.
   Bar: at least 1 point better than now on sound 1 and not worse than now by more than 0.3 on either picture trial. One final for both tasks. Confirmed on networks 21 to 23 only.

**Overlooked? Four checks from rereading the whole method after Aldo asked, written 25 Dec 2026 at 11:50, before any was run.** Full size, no labels unless a row says TRUE. All three trials, sound 2 left alone.
A. Same judge for everyone. The guesses on the pile use a formula (within-network answers + every-layer mixture + joint reader) that new inputs never get. A fourth final is added to check 3 above: that same formula applied to new inputs. Same bar:
   at least 1 point better than now on sound 1, no more than 0.3 worse on either picture trial, one final for both tasks. If two pass, the one with the best average of the three trials.
B. UNTRAINED networks as a control for reading every layer. Same rules, same first answers from the trained networks, but every-layer signals from networks that never learned anything. If these come within 2 points of the trained ones on a task,
   the gain there does not come from what the networks know, and the report must say so. This can only count against me.
C. The random-mistake curve of check 1 (43, 50, 60, 70% right), three draws each.
D. Learn from the surest guesses only (surest half, surest quarter within each guessed category), or from sharper or softer guesses. Bar: at least 1 point better than now on both picture trials and not worse on sound 1.
Anything picked is confirmed on networks 21 to 23 only.

**New idea D, the data sets the weight of the networks' own scores, written 25 Dec 2026 at 11:56, before the test.** Final = (weight) x own scores + joint reader. The weight is 1 by hand today. It should be small where the unlabeled pile already teaches the reader well (sound) and large where it does not (pictures).
Four ways to set it with no labels, all from the pile, where every input's reader score comes from a solve that never saw it: (1) the two-number least squares of my guesses on both scores, (2) the weight under which my guesses are most likely, (3) the same on the surest half only,
(4) how well the reader predicts the guesses it never saw, r: weight = (1 - r) / r.
Bar: at least 2 points better than now on sound 1, no more than 0.3 worse on either picture trial, one way for both tasks. A sweep with labels is printed only to see where the best weight lies. Several ways are tried on the same trials, so the winner is confirmed on sound 2 (one reading) and then on networks 21 to 23.

**Idea D, second part: even out once, not twice, written 25 Dec 2026 at 11:57, before the test.** In the last step the offsets now push the pile's average answer halfway to even again. Instead: no offsets, or offsets that make the pile's average answer equal the category shares of my own guesses.
Crossed with three weights for the own scores: 1 (now), (1 - r) / r, and 0. Nine rows, all printed. Named in advance as the one I expect: guesses' shares with (1 - r) / r. Same bar: sound 1 at least 87.0, pictures 1 at least 43.1, pictures 2 at least 44.0.
If more than one passes, the best average. This is the last search on this step on these trials. The winner gets one reading on sound 2 and then networks 21 to 23.

**Uneven picture pile, written 25 Dec 2026 at 11:59, before the test.** The pile and the held-out pictures are thinned with the same random shares per category (each category keeps between 30% and 100%, about as uneven as the words). Three draws per trial, full size. Labels only build the uneven pile, no method sees them.
Reading: if my lead over the best of evened out and the published last-layer method (128 8 raw) shrinks by more than 1 point against the same rows on the even pile, the picture scores lean on the even pile, and every report must say so.

**New information for pictures, the list, written 25 Dec 2026 at 12:03, before the test.** The gate is check 2 above: with TRUE labels, reader + new signals at least 2 points over the present reader (49.4 | 50.5) on BOTH picture trials. Anything below is dropped with no label-free test. Signals added to every layer's averages:
the 56 signs per network; the spread, strongest value, share of places switched on, and the switched-off side (before the cut at zero) of every unit; averages per quarter of the picture; which units fire together (layers 5 to 8); and all of them at once.
Each is added at 0.3 and at 1 times the weight of the present signals. The better of the two counts, which leans toward passing, so a miss is a clear miss.

**Confirming "read every layer" on sound, written 25 Dec 2026 at 12:07, before any network of seeds 21 to 23 exists.** This is the one lead still standing. It is NOT the opening asked for: that needs pictures too, and there this method loses to the last-layer rival. It is a smaller claim: on sound, with no labels and no gradient steps, inside one network's size and work.
- Method, nothing left to choose: networks squeezed by need as in final.py, the published mixture fed every layer's averages at its published settings (128 directions, softness 4, raw start), then one plain final layer on averages and spread. In final.py: "published, EVERY layer, 128 4 raw, ridge".
- Rivals, same squeezed networks: the published method on the last layer, all 16 rows of final.py, plus evened out and raw. The BEST of them on each seed counts, picked after seeing them, which leans against me.
- Networks: sound, seeds 21, 22, 23, ten each, the same recipe, the collapse rule as written.
- Scored on the validation archive (never opened so far), first 5,000 clips of a fixed shuffle among the 30 words of that seed. Pile as before, from the training archive. Words matched BY NAME, and the run stops if a word is missing or if the networks, told which one should answer, get less than 90% there.
- No voice may be in both the pile or the networks' training and the scoring: checked by speaker code, clips of shared voices are left out and counted.
- Pass: at least 5 points over the best rival on average over the three seeds, and ahead on 3 of 3. Between 0 and 5 on average is reported as "helps, but below the mark". One reading, no reruns except for a crash before any score is printed.
- final.py, core.py, pack.py, lib.py, own.py, theirs.py and methods.py are copied to join-test/frozen_sound_check now (file hashes in HASHES.txt there), and the confirmation runs from there.

**Why does reading every layer help on sound but not on pictures? Written 25 Dec 2026 at 12:08, before the test.** An explanation, not a method, so no bar, only readings fixed first. Sound has 3 words per network and about 167 inputs per word, pictures 10 categories per network and 50 inputs each.
Pictures cut to 3 categories per network (30 in all, 1,500 inputs, three random choices per trial): if reading every layer now beats the last layer there by 3 points or more, the number of categories matters. If not, it is the task. Sound cut to 50 inputs per word: if its gain falls under 3 points, the number of inputs matters.
Both compared as: published method on the last layer (best of 128 4, 256 8, 128 8, 20 2, all raw start) against published method on every layer (128 4 raw), mixture only, full size.

**The missing rival on sound, written 25 Dec 2026 at 13:17, before it was run.** The published JOINING method (grouping units, KF-Linear, the one checked on five pairs) was never run on the fresh sound sets. It is run now on seeds 21, 22, 23 and can only count against me.
- All ten networks grouped into ONE network of exactly the normal widths, so exactly one network's size and work. It gets the same 2,000 mixed unlabeled clips my squeeze gets. Its last layer is solved for the networks' own scores as in final.py.
- Read with the same 18 rows as the other rivals (raw, evened out, and the adapted PACIL on the last layer in all 16 settings). Its best row per seed counts.
- If its best row beats the best rival of item 93 on a seed, that seed's gain is recomputed against it, and the pass mark is read again: 5 on average and 3 of 3.
- Reading every layer of the grouped network is also printed, only to see, and never as a rival or as my method.
- Its smoothing strength is tried both ways I have used before (chosen by itself, and fixed at 10 as in the picture check), so the best of 36 rows per seed counts for it. (Added before it was run.)

**Two new picture leads, okayed by Aldo, written 25 Dec 2026 at 13:38, before any was run.** Existing networks only, no downloads. Adjusted where noted.

**Lead E, signals weighted by their effect on the answer.** For the top two convolution layers of every network: the signal entering each spot times how much that spot's output moves the evenly weighted sum of the network's scores (one backward pass, no label), summed over all spots. That is the slope of the scores for that layer's weights.
Both sides shrunk by fixed random mixes to 64, so 4,096 signals per layer and network. Added to the present reader at 0.3 and at 1 times its weight, better one counts, as in the last gate. Bar: TRUE-label score up by at least 2.0 on BOTH picture trials (from 49.4 | 50.5).
If it passes: the same from untrained networks must not give such a gain, and the backward pass is counted in the work before any claim. If not: dropped.

**Lead F, group along what the networks' scores respond to.** The idea: the published mixture keeps the 128 directions in which inputs vary most. For words that may be the word, for pictures something else.
1. First check (TRUE labels only measure). Share of the difference between categories that lies in the top 128 directions of the pile, every layer's averages, standardized. Category averages from two separate halves of the pile are multiplied, so that chance differences cancel (my addition: with 50 inputs per category the plain share would mostly measure noise).
   The lead goes on only if the share is at least 10 points lower on BOTH picture trials than on sound 1. Also printed: pictures cut to 3 categories per network, so that 100 against 30 categories is not mistaken for the cause (my addition). If the cut pictures are not at least 10 points lower too, the explanation is wrong or unproven and the lead is dropped.
2. Only then: a plain reader (strength .3) predicts each network's standardized scores from the OTHER nine networks' signals. Its strongest directions, at most 100, replace the top 128, and the same mixture runs along them (softness 4, raw start). Pile inputs are always read by a solve that never saw them (my addition: otherwise pile and new inputs would not look alike).
   Two rows: the mixture itself, and one plain final layer on every layer taught by it. Extra row, agreed by Aldo: directions straight from the weights, the right singular vectors of each network's final layer, last-layer signals only, same mixture.
3. Bar: one and the same row at least 1.0 over 43.4 AND 44.3 on pictures and at least 87.6 on sound 1, full size. One try, no second round of tuning. A pass still needs one network's size and then fresh networks.

---

## The published transformer test, written 25 Dec 2026 at 14:06, before any network of it was trained

**Asked by Aldo:** beat the published joining scores on CIFAR-100. Source, read directly in its newest version (2507.00037, Tables 2 and 17, test pictures, 5 seeds): a small transformer (7 blocks, 384 wide), networks with separate categories.
| | 2 networks | 4 networks | 6 networks |
|---|---|---|---|
| All networks run together (their "ensemble", k times the size) | 63.7 | 53.4 | 45.4 |
| KD, one new network trained to copy them | 41.0 | **47.0** | **43.6** |
| KF-Gradient, best joining score | 54.4 | 41.4 | 34.7 |
| KF-Gradient without labels ("Uniform") | 54.2 | 41.3 | 34.2 |

**Said openly.** (1) The highest one-network score at 4 and 6 is KD, not joining. KF-Gradient also takes training steps (up to 100 rounds per block), so KD cannot be waved away as "retraining". Both are shown and I say which one is beaten.
(2) Their 5,000 joining pictures come only from the FIRST network's categories. Mine cover all categories, without labels. So the published numbers only check my copy. The comparison that counts gives every method the same mixed 5,000 pictures.
(3) MuDSC's 56.0 (2 networks) uses a ResNet20 whose outputs are taught to match CLIP's word codes. That needs a download, so it is left out until Aldo says otherwise.

**Pictures.** The 50,000 training pictures only: of each category 400 train the networks, 50 go in the unlabeled pile (5,000), 50 score (5,000). Three separate groups. The CIFAR-100 test pictures stay closed until Aldo says yes to opening them.
**Networks.** The authors' recipe: Adam, rate .001 with 5 warm-up rounds then cosine, penalty 5e-5, smoothing .1, crop, flip, their 25 picture changes, CutMix from round 5 until the last 5%, 225 rounds for 4 networks, batch 128. Differences: half-precision arithmetic, the last network is kept, a tenth of the pictures held out for the pile and a tenth for scoring.

**Order, each step can stop the line.** Set 1 (4 networks) is for development only.
1. *Network 1 alone.* It must reach 73% on its own 25 categories (published 19.2 to 20.4 of 100, so 77 to 82, with fewer pictures here). Then it is squeezed to one quarter of a normal network's storage AND multiplications, counting everything. At most three versions of the squeezer. Stop if the best loses more than 8 points on its own categories.
2. *All four trained.* All together must be within 5 points of 53.4 (fewer pictures here), else my networks are not theirs and nothing is compared.
3. *Full size, same mixed pile:* best label-free reading against all networks together and against KD taught by scores only. It must beat KD by at least the loss seen in step 1, else stop and report.
4. *Inside one network,* against KD, KF-Gradient, KF-Gradient with my reading on top, and all networks together squeezed the same way. One frozen method. Then three fresh sets, used once.
**To claim a win:** ahead of a rival on all three fresh sets and by at least 2 points on average, said per rival. Beating KF-Gradient but not KD is reported as exactly that.
Choice of reading: by picture results. Reading every layer LOST on pictures, so it is not carried over because it won on sound.

---

**The CIFAR-100 test pictures, noted 25 Dec 2026 at 14:21.** Aldo was asked whether they may be opened once, for the final score only, and said yes (13:51). So they are opened ONE time, for the published transformer comparison and nothing else. The CIFAR-10 and 20 Newsgroups test files stay closed.
Before that: all choosing on the held-out training pictures; the final method, its settings, the rivals and theirs, the networks and the mark written here and frozen; then everything is scored in one go and reported whatever it shows. If no method earns a final score, they stay closed.

**Why does reading every layer help on sound but not on pictures? Second try, written 25 Dec 2026 at 14:21, before the test.** Asked by Aldo. It runs on the processor while the card trains the first transformer. An explanation, not a method. Old trial networks only (pictures 1, 2, sound 1, 2), at full size.
*The idea:* the first guesses are the reason. On sound about 66% are right, on pictures about 36 to 43%, so on pictures the extra layers may learn the mistakes more thoroughly.
*The test:* the same share of right guesses on both tasks, from 30% to 100%. Worse guesses: in randomly picked right ones, the true category swaps its score with the networks' own best wrong one, so the mistakes are the networks' own kind and the confidence stays the same. Better guesses: in randomly picked wrong ones, the true category swaps with the top one (true labels, only to measure).
From the same guesses, two readers learn: one from the last layer, one from every layer. Two ways of learning: one plain final layer straight from the guesses, and the published mixture first. Each reader gets its best setting out of the same short list. The own scores of the scored inputs are not used, so only what was learned counts. "Lead" = every layer minus last layer, in points.
*For the idea:* with about 43% right, the lead on sound falls to 2 or less, AND with 66% or more right the lead on pictures reaches 2 or more, on both trials each.
*Against it:* the lead on sound is still 5 or more with 43% right, AND the lead on pictures stays under 1 up to 80% right. *Anything else:* the guesses are part of it at most, and I say so.
**A second idea, mine, written at 14:26 before any result of it (one line of the first test had been seen: pictures 1, 30% right, lead +1.6).** A network only had to tell its OWN categories apart, so its last layer may throw away what tells unfamiliar ones apart, while its earlier layers still hold it. If words share more parts (sounds) across networks than pictures share, reading earlier layers would help there.
*The test:* one network at a time, one layer at a time. With true labels (only to measure) a plain reader learns all categories from that layer's averages and is scored on inputs of categories that network NEVER saw, choosing among those only. Average over the ten networks.
*For it:* on sound the best earlier layer beats the last layer by 5 points or more, and by at least a fifth of the last layer's score, on both trials, while on pictures the best earlier layer is within 2 points of the last or below it. *Against it:* the earlier layers gain as much on pictures as on sound, or nothing on sound. The same is printed for each network's own categories, as a comparison.
**Two controls for the second idea, added at 14:34 after seeing sound 1 and pictures 1, so description only, no pass or fail.** (1) Choosing among the same number of unfamiliar categories on both tasks (27, drawn at random five times on pictures). (2) The same reading from networks that never learned, to see how much of it was learned and how much is already in simple averages of the input.

**The transformer test, rules tightened 25 Dec 2026 at 14:46.** Seen so far: network 0 alone and its shrink test (item 112). NOT seen: any score of four networks together, any reading, any rival. Reason: shrinking to a quarter costs almost nothing, so the old gate in step 3 ("ahead of KD by at least the loss of step 1") would test nothing.
1. **The baseline to beat is "shrink and average":** the four networks shrunk side by side into one normal network, their scores averaged as in the published "ensemble". That is known shrinking plus plain averaging. If it alone beats KF-Gradient or KD, that is reported as exactly that, not as a method of mine.
2. **My reading earns credit only if** it beats shrink-and-average on all three fresh sets and by at least 2 points on average. Otherwise the result is "shrink and average", full stop.
3. **To say KD is beaten:** ahead of BOTH the strongest KD I can train on the same pile AND the published 47.0 on the test pictures. The same for KF-Gradient with 41.4.
4. **No evening out for free.** The practice pile holds exactly 50 of each category, so any step that evens out categories is handed the truth (item 84), and KD and averaging are not. A reading without such a step is preferred. One with it may only be frozen if it also leads on a clearly uneven pile.
5. **Fresh sets:** the unlabeled pile is 5,000 pictures drawn at random from the 50,000, not evened. The other 45,000 train the networks (the scoring tenth goes back into training, closer to the authors). Scoring happens once, on the CIFAR-100 test pictures, for all fresh sets and all rows together. Set 1 stays practice.
6. **Room for the reader:** its tables and work count too. The final joined file is recounted from its bare tables, like network 0.
7. **Choice of shrinking:** if it keeps the networks' own scores but loses what tells unfamiliar categories apart, it is chosen by that, measured on network 0 with true labels on practice pictures.

**The baseline is raised, 25 Dec 2026 at 16:26, after the first scores of four networks together on set 1 (practice), before any rival's score.**
The published way to run all networks together (average of all 100 scores) gives 50.1 on the practice pictures. Reading each network's OWN scores as they are gives 53.6 with the same four networks, no extra step, no extra size. A baseline of 50.1 would have handed 3.5 points to any reading of mine for free.
1. From here on the baseline is the better of the two: **shrunk networks side by side, each network's own scores as they are.** My rule 2 (three fresh sets, at least 2 points on average) is counted from that.
2. The rivals get the same help: KD is also trained with own scores as the teacher ("strongown"), and KF-Gradient's last level is also taught by them. A rival's best version counts.
3. The published grouping step (PACIL's mixture) on the last signals is now the leading reading. If it is the one frozen, it is credited to its authors. Mine would only be using it here, inside one network's size.

**Rivals and final scoring, written 25 Dec 2026 at 16:31, before any rival's score was opened (a second opinion was asked first).**
1. **Is my copy of a rival good enough?** On set 1: KD with the authors' settings must land within 5 points of 47.0, KF-Gradient within 5 of 41.4. If KF lands lower, it is run again as published (pictures of the first network's categories only) to tell a bad copy from an effect of the pile. Beating a broken copy proves nothing and is not reported as a win.
2. **The strongest KD I can train must also include a warm start:** the new network begins as a copy of network 1 (KF-Gradient does too), learns from own scores as they are, all of the pile, 600 rounds ("strongwarm"). Set 1 picks ONE strong KD, by its practice score. The fresh sets get that one and the authors' version.
   If a strong KD reaches the four-in-one network, that is reported and the plan changes before any fresh network is trained.
3. **What is frozen for the fresh sets.** Main row, for every claim against a rival: the networks shrunk side by side (share .19 each, 256 directions, mix .3), each network's own scores as they are. No reading setting in it was tuned on scored pictures.
   Second row: the same plus the published grouping step (PACIL's mixture, 128 directions, softness 10, last signals). One setting, no more trying. It counts as a gain only by the old mark: ahead on all three fresh sets and by at least 2 points on average. My own readings are dropped here (item 119).
4. **The CIFAR-100 test pictures open once, so 4 AND 6 networks are both finished before that.** Fresh runs only save files, they cannot score. One final script scores every row of every set in one go. Before that it must give the known practice scores of set 1 again, and recount size and work of the joined file with its table.
5. **Wording if it wins:** known shrinking and a known reading, used on networks with separate categories inside one normal network's size and work, without labels or training steps. The result is the comparison, not a new method.

**Fresh sets for the transformer comparison: 31, 32, 33**, each with 4 and with 6 networks (written 16:45, none trained). For 6 networks the joined file uses share .16 each and 208 directions, chosen from the shrink test of network 0 alone, without any practice set of 6.

**Scope decided by Aldo, 25 Dec 2026 at 16:54:** this study only joins networks that are already finished. Changing how a network is trained (for example teaching it to notice pictures that are not its own) is left out here and kept as an idea for a separate study.

**How few unlabeled pictures does joining need? Written 25 Dec 2026 at 17:11, before the test.** Exploratory, practice set 1 only, not part of the final claim unless it is frozen for the fresh sets before they are used. Known when this was written: the strong warm-started KD had 50.9 after 50 of 600 rounds with 5,000 pictures and may catch up with the joined network.
*Why:* joining is a direct calculation, KD is training. With few pictures training may fall apart sooner. "Any finished networks" with only a handful of unlabeled pictures is also a common real case.
*The test:* the joined network with the frozen settings, made from 100, 250, 500 and 1,000 pictures of the pile instead of 5,000 (first ones of the same random order). Then the rivals on the same few pictures: KF-Gradient, and the best strong KD with at least as much computing time as I gave the join, and at least 5,000 training steps.
*Reading:* the join "needs few pictures" only if it keeps at least 90% of its 5,000-picture score (48.7 of 54.1) with 500 pictures or fewer. It has a real advantage there only if it is also at least 5 points ahead of the best rival with the same pictures. Otherwise this line is dropped and reported as such.

**Gap tests on practice set 1, written 25 Dec 2026 at 18:20, before running them.** Asked by Aldo. Exploratory, 100 pictures each (53.3 on average is the reference, three draws lay between 52.8 and 53.9), own scores as they are, no setting is chosen from them for the final test without saying so.
1. *How far can it shrink?* All four networks together in about 48, 32, 20 and 12% of a normal network's work instead of 76%. A loss of 2 points or less at 32% would mean these networks are far bigger than their task needs, so "fits inside one network" is an easy test here and has to be said, or made harder (more networks, or a smaller network type).
2. *Do the pictures have to be of the right kind?* 100 pictures from another set (CIFAR-10 training file, already on this computer) and 100 pictures of pure noise. At least 48 from CIFAR-10 would mean finished networks can be joined even when their own kind of pictures is gone.

**Readings reopened, 25 Dec 2026 at 18:23.** Rule 3 of 16:31 allowed no more trying, rule 2 said the plan changes if a strong KD catches up, and it has (item 137). So new readings may be tried again, under these limits:
1. Only on practice set 1, every try is logged, also the failures. Whatever is chosen must then hold on a SECOND practice set (seed 2, not trained yet) before anything is frozen: at least 1 point over the plain joined network there. The fresh sets stay 31, 32, 33.
2. Any help that is not tied to joining (more views of a picture, better guesses, shrinking to free up work) is offered to the strongest KD as well.
3. "Any finished networks" only: nothing may change how the networks were trained.

---

**THE CHANGED PLAN, written 25 Dec 2026 at 18:35.** Seen when written: everything up to item 154. NOT seen: any score of KD with 100 or 500 pictures, of KD with unrelated pictures, of a 3-minute KD, any 6-network set, any fresh set.
**What may be claimed, each on its own, each on all three fresh sets (31, 32, 33) for 4 and for 6 networks, on the CIFAR-100 test pictures, opened once:**
- **A. Ahead of the published joining method.** The plain joined network from 5,000 unlabeled pictures against KF-Gradient (better version of the two I run), and against the published 41.4 (4 networks) and 34.7 (6). Mark: ahead on all three sets and by at least 5 points on average.
- **B. Level with the strongest KD, without training.** Said only as a tie: average difference within 2 points, with both training steps and minutes printed. If KD is more than 2 ahead, that is what is reported.
- **C. Few pictures.** The plain joined network from 100 unlabeled pictures (one draw per set, random order number 9, fixed here) against the best rival with the same 100, and against KD with 5,000 UNRELATED pictures, because those are easy to get. Mark: ahead of both on all three sets and by at least 5 points on average. If KD with unrelated pictures comes within 5 points on practice set 1, C is dropped before the fresh sets are scored.
- The grouping step is shown as an extra row for the joined network AND for every rival, credited to its authors. No claim hangs on it.
**What is dropped:** "beats the strongest KD with 5,000 pictures" (item 154), the "torn" signal (item 141), my own readings (item 119).
**Practice set 2** is seed 2 with SIX networks. It checks the 6-network setting (share .16, 208 directions), never tried so far. It must keep at least 90% of what all six reach together at full size, else the setting is changed there, before any fresh set of 6 is joined.
**Always said with it:** FS-Merge (joins random-start transformers with gradient training, made for few pictures) was not run. So "ahead of KD and KF with few pictures", never "best".

---

**ONE METHOD FOR PICTURES AND SOUND? Rule written 25 Dec 2026 at 19:02, before any row below was computed.** Aldo said yes (18:58) to running the picture recipe on sound and to ending the noise tests after the 2,000-picture run. Old sound PRACTICE sets 1 and 2 only. Sets 21 to 23 and the validation recordings are used up, so this gives practice scores and no second confirmation.
**Already seen when written, so not a surprise if it comes back:** joined sound networks, raw 69.3 | 68.4; grouping on the last layer 128/8 77.3 | 76.4; every layer 128/4 85.8 | 81.0, and with one plain final layer 87.8 | 82.4 (that squeeze was steered by my dropped rule, not by each network's own scores). At full size grouping 128/10 on the last layer gains +6.1 | +5.9. Transformers at full size: last signals and every block both 55.4 at 128/20, every block 48.2 at 128/4. KF on sound sets 21 to 23: raw 71, best of 18 rows 76 to 80, every layer 86 on set 21.
**The candidates, same settings on both tasks, nothing chosen per task:**
- **P** shrink each network, read its own scores as they are.
- **G** P, then the published grouping step on the last signals (128 directions, softness 10).
- **E** P, then the same step (128, 10) fed by every layer's average signals. No plain final layer after it, because that costs 8 to 10 points on the transformers.
**Mark for "one method works on both".** The SAME candidate, on sound 1, on sound 2 and on transformer practice set 1: (1) inside one normal network's numbers and multiplications, everything counted; (2) at least 5 points ahead of KF on each set, KF getting the same grouping step, last layer or every layer, its better one counts; (3) on average over the two sound sets not more than 2 points behind the strongest KD I can train, KD getting the same step too. If several pass, the simplest one is taken, in the order P, G, E.
**If none passes, the report says so plainly and presents two methods.** The gap to the every-layer row with a final layer (87.8 | 82.4) is printed whatever happens.
**KD on sound:** must be taught by the best label-free guesses the full-size networks can give (every layer), not only by their raw scores, and be tried from network 1 and from a random start. Until that has run, the sound result of 13:01 may be called "ahead of KF and of last-layer readings", never "ahead of KD".
**My expectation, for the record:** P fails on sound (own scores are weak there), G is close to KF, E may pass against KF. KD is open.

**One more candidate, written 19:12, before any score of it was seen.** Seen already: item 166 (sound wants softness 4, transformers 10 or more). So this is an idea made AFTER seeing practice scores, and it is said that way.
- **S** = E, but the softness is not a chosen number. It is set by the unlabeled pile so that the grouping has EQUAL SAY with the networks' own scores: softness = (spread across categories of the grouping term) / (spread across categories of the log of the starting guesses), averaged over the pile, renewed in every round of the step. Same formula everywhere, the constant is 1 and is not tuned. 128 directions, every layer (transformers: class token of every block and average token, as before).
- It is tried ONCE. Check on sets that had no part in the idea: the old VGG picture sets 1 and 2, where it must not be more than 1 point below E or G at 128/10. If it fails there or on the marks above, it is dropped and no other softness rule is tried.

---

**HOW ACCURATE CAN IT GET? Rule written 25 Dec 2026 at 19:36, before any score below.** Decided by Aldo at 19:00: accuracy is the main line again. How little a join needs is a side result.
**Already seen:** joined 54.1, with grouping 56.7; truth on the 5,000 pile pictures added to own scores 58.5 to 58.7; a plain final layer with true labels only 50.2 (so NOT a limit: it throws the own scores away); perfect scale and offset per network +0.1; old VGG pictures 53.1 with 45,000 labels while label-free stays near 43; every block against last signals on unfamiliar categories 39.9 against 38.5 (item 115).
**Finish line, published:** one transformer of this kind trained on all 100 categories 73 to 74 on the test pictures (2507.00037 Table 5, read through a tool), from more pictures than my networks had.
**The measurement (practice set 1, true labels ONLY to measure).** Every reader starts from the networks' own scores and learns a correction from the signals of every block of all four networks. 5 folds over the 10,000 pictures no network was trained on. 2,500, 5,000 and 8,000 labels. A linear reader and a one-hidden-layer reader, strengths picked inside the training folds. Control: the same readers on the signals of four UNTRAINED transformers, also starting from the trained networks' own scores. What the trained signals add over that is what the networks know, the rest comes from the labels.
**Marks.** Truth on 5,000 pictures, better of the two readers:
- 61 or more: there is room a label-free method could reach. One new label-free attempt, written down first, confirmed on practice set 2.
- under 61: the search for readings is closed, and the report says that these finished picture networks are near their limit for readers of their signals, and that being joined is not what holds them back.
- Larger label counts only describe. If only they help, one label-free run with more unlabeled pictures is allowed, rivals getting the same pictures.
**The idea "trust a guess less when the networks disagree":** upper limit first. The grouping table is built (a) from the TRUE pile labels, (b) from only those guesses that are right. If neither beats 56.7 by 2 points, no way of weighting guesses can help and the idea is closed.

**Candidate V, written 19:42, before any score of it.** Not a new reading: a better target for the shrinking. The last layer of each shrunk network is solved again, by direct calculation from the unlabeled pile, so that its scores from ONE look match the average scores of the FULL network over six changed copies of the picture (mirrored, moved by 2 pixels). No labels, no training steps, same size and work. KD has this help already (it learns from changed copies). Mark on practice set 1: at least 1 point over 54.1 plain, and not lower with the grouping step (56.7). Then it must hold on practice set 2. Tried once, ridge strength chosen by how well held-back pile pictures are matched.

**Addition to the limit test, written 19:53.** Seen: with class signals and averages of every block, truth on 5,000 pictures gives 58.6 (8,000: 59.0), under the mark of 61. Not seen: anything below. Before the word "limit" is used, one more check, because averages throw away WHERE something is in the picture: signals also from the four quarters of the picture and their spread, every block, all four networks, and a curved reader (RBF kernel) beside the straight one. Same pictures, same folds, same start, same mark (61 at 5,000 labels). If this passes, one label-free attempt is allowed as written. If not, the search is closed for this setup.

**Six looks, rule written 19:57, before the score.** Aldo said yes here at 19:57. Practice set 1, the joined network (share .19), grouping step 128/10. Six looks at every scored picture: as it is, moved by 2 pixels two ways, and the mirror of each (the same six as in candidate V). The six answers are averaged (average of the logs). Two rows, both named now, the better one counts: the grouping table made from the pile as it is, and made from the pile in all six looks. This ignores the work budget (about six times the work), so it is only a measurement of what extra looks could give at best, never a result. **Mark: 58.7 or more (2 points over 56.7). Less: the idea is closed.** If it passes, stop and report: spending looks only on close calls, and counting work as an average per input, is Aldo's choice and not made yet.
Known already: two looks with grouping 57.3, two looks without 54.9.

---

**EXTRA LOOKS ONLY ON CLOSE CALLS, rule written 25 Dec 2026 at 20:15, before any score of it.** Decided by Aldo: extra looks first, so the proof can use the recipe with the looks. This is a second way of counting work: **an AVERAGE per picture of at most one normal network.** The strict count (every picture inside one network's work) stays the main result and is always shown beside it, and the largest work for a single picture is printed too.
Seen: item 180 (all pictures get six looks: 58.9 at share .19), item 155 (share .12, work .48: one look 55.4, two looks for all 56.3 with grouping). Not seen: any row below, any moved look at share .12.
**How.** Joined network with grouping 128/10 (table from the pile as it is). Looks in this fixed order: as it is, mirror, moved, moved mirror the other way, moved the other way, moved mirror. Answers averaged in the log. A picture gets another look while the gap between its top two answers is below ONE number. That number is set on the unlabeled pile so that the average work there is .98. No labels, no training.
**Rows, all named now:** two sizes (share .19, one look .7601; share .12, one look .480), three ways: (A) one extra look for close calls, (B) all five extra looks for close calls, (C) one at a time until the gap is wide enough. Control: the same number of extra looks spent on random pictures.
**Mark on practice set 1:** the best row must reach 57.7 (1 point over 56.7) with an average work on the scoring pictures of at most 1.00. Less: extra looks are dropped from the recipe. If it passes, that one row is frozen and must beat the one-look recipe again on practice set 2 before any fresh set is scored with it.
**Rivals:** KF and KD are one full network, so one look already uses their whole budget. They are still shown with the same looks over budget, so nobody can say the looks were kept from them.

**Extra looks, first try: MISSED on work, and one repair (written 20:19, before its score).** Row C reached 57.9 (share .19, average work 1.010) and 58.2 (share .12, 1.022). The mark needs at most 1.00, so both fail as written. Reason: the cut-off was set on the very pile pictures that built the grouping table, and those look clearer than new pictures do (pile average .980, scoring pictures 1.02). Repair, no labels involved: the pile is split in five, each fifth is judged by a table built from the other four, and the cut-off is set on those gaps so that the average work is .98. The final table still uses the whole pile. Nothing else changes, only way C, both sizes, same mark (57.7, work at most 1.00). Tried once. This is a second try on the same scoring pictures and is called that. If it passes, share .12 or .19, whichever scores higher, is frozen and must beat the one-look recipe on practice set 2.

**Extra looks: the repaired row PASSES on practice set 1 and is FROZEN (20:20).** Share .12, 176 directions, mix .3, own scores as they are; grouping 128/10 from the whole pile; looks one at a time in the fixed order, until the gap between the top two answers reaches the cut-off set by five-fold on the pile at .98 average work. 58.2 at .976 (share .19: 57.9 at .982, control 56.3).
**Confirmation on practice set 2 (seed 2, networks not trained yet).** First with 4 networks. The frozen row must be at least 1.0 point ahead of the one-look recipe (share .19, grouping) on the same pictures, with average work at most 1.00. Between 0 and 1: reported as a small gain, not part of the main claim. Below 0: dropped. Then the same with 6 networks (one-look recipe there: share .16, 208 directions), as a second reading. Nothing is adjusted on set 2. Average work is always printed next to the largest work for one picture (2.88).

---

**THREE TESTS, rules written 25 Dec 2026 at 20:52, before any score of them.** Okayed by Aldo. Practice sets only: joined sound 1 and 2 (soundjoin), joined transformers 1 (share .19), full-size picture VGGs 1 and 2. No labels except to score.

**1. SELF-PICK.** This takes back my line "no other softness rule"; it is a new try and will be called one. The scores of most settings on the menu were already seen. Menu: last layer 128/10, every layer 128/10, every layer 128/4, every layer equal say, each with and without the plain final layer (8). Yardstick, one number: the pile is cut in three; one table is built from part 1, another from part 2, and on part 3 the first reads the input as it is, the second the slightly changed input (mirror for pictures, 2 frames later for sound). All six orders, average share of equal answers. Highest wins. Floor: a setting is out if more than 10% of the categories get under a fifth of an even share. **Mark: the pick is within 1 point of the best setting of the menu on all five sets.** If it passes it must repeat on transformer set 2 and on new sound practice sets 3 and 4.

**2. HOLD (against one category swallowing another).** Seen before writing: on sound 2 word 21 falls from 189 right of 201 to 9 after grouping, taken by word 29; about 4 points. Change: after each round every group's direction is the even average of what the round gives and what the group's starting guesses give (weight 1). Known idea: 2611.23591, 2606.17160, 2612.02323, TransCLIP 2406.01837 hold groups to their starting point. Weights .3 and 3 are printed only to look. **Mark: at every layer 128/4 with the final layer, average gain on sound 1 and 2 at least 1.5, and on the three picture sets at last layer 128/10 never more than .5 lower.** Because it was thought up on sound 2, it counts only if new sound sets 3 and 4 gain at least .5 on average and neither loses more than .3.

**3. EXTRA LOOKS ON SOUND, upper limit only (over budget).** Six looks: as it is, 2 frames later, 2 frames earlier, 3 dB louder, 3 dB quieter, 1 frame later. Never mirrored. Every layer 128/4 with the final layer, table from the pile as it is. **Mark: 2 points on average over one look.** Less: no extra looks on sound.

**Crash repair, written 23:05, no score of practice set 2 seen.** On set 2, network 0, one inner layer keeps 8 units that give the same value for every picture. Least squares on inputs without any spread crashed. Repair in vitsq.solve: with zero spread the weights are 0 and only the constant is kept, which is the least-squares answer. It acts only where the code crashed before, so set 1 and the frozen recipe are unchanged to the last digit.

**Extra looks: PASSED on practice set 2 with 4 networks (23:13): 58.6 against 56.7, work .998.** They go into the recipe for the fresh sets, on the average count; the strict one-look row stays beside it. The six-network reading follows and changes nothing in the recipe.

**TABLE FROM ALL LOOKS, rule written 23:25, 25 Dec, before any score of it.** Now the grouping table is built from the 5,000 pile pictures as they are, yet it reads six kinds of looks. Change: the table is built from all six looks of the same 5,000 pictures (30,000 rows, no new pictures, no labels, same size and work of the joined network). Everything else as frozen, the cut-off again by five-fold on the pile (all looks of a picture stay in one fold) at .98 average work.
**Mark, on practice sets 1 and 2 with 4 networks: average gain at least .5 over the frozen recipe, neither set lower, average work at most 1.00.** One try. Both sets have been seen with the frozen recipe, so a pass counts only if it repeats on the six-network set 2.

**BUDGET GUARD for the fresh sets and the final score, written 23:25, 25 Dec.** Reason: on set 2 the average work came out at .998, so it could pass 1.00 elsewhere. Pictures are read in one fixed random order (seed 0). A running total is kept. As soon as another extra look would leave less than one look for each picture still to come within an average of 1.00, all later pictures get one look. So the average can never be above 1.00. No labels, nothing to choose. The cut-off stays aimed at .98. The setting is "budgeted batch classification" (MSDNet) and is named so.

**LOOKS MADE AS IN TRAINING, rule written 23:39, 25 Dec, before any score of it.** Seen in the training code: the networks learned from pictures moved by up to 4 pixels with a BLACK edge, mirrored or not, never zoomed. My four moved looks fill the edge by repeating the border, which the networks never saw. Change: the four moved looks are moved by 3 pixels each way with a black edge. Order, table, cut-off, share .12 as frozen. Zoomed looks are not tried, because training never had them.
**Mark, practice sets 1 and 2 with 4 networks: average gain at least .5 over the frozen recipe, neither set lower, average work at most 1.00. One try** (no other distance). Then it must also be ahead on the six-network set 2, otherwise the frozen recipe stays.

**THE FINAL RUN, pieces built 23:40, 25 Dec, no fresh set trained, no test picture opened.** Every fresh set gets: joined_S_K (vitjoin.py, one look), joinedlooks_S_K (lookjoin.py, share .12, cut-off from the pile), and for every rival its own grouping table (rivaltable.py) from the same pile. vitfinal.py prints for each set: all networks at full size; joined plain; joined with grouping; joined with grouping and extra looks (average work, budget guard); each rival plain and with grouping; and, marked "over budget", the joined network and every rival with six looks for every picture. Answers are saved set by set.
Rehearsal on practice sets 1 and 2: it must give the known practice scores again (set 1: 54.1, 56.7, 58.2; set 2: 54.7, 56.7, 58.6; rivals with grouping on set 1: 56.1, 50.5, 43.4, 45.3), each within .3.

---

**TEXT, SECOND TRY. Rule written 26 Dec 2026 at 00:53, before the data was on this computer.** Suggested by Aldo. The download is asked for by name.
**Why again:** on 20 Newsgroups untrained networks and raw text did as well as trained ones (about 11,000 texts, word-count networks). That miss stays in the report whatever happens here.
**Data:** DBPedia Classes, level 3, 219 categories, about 241,000 training texts, one source only. If this one fails, text stays a miss and no third dataset is tried. Its test file stays unread until one final score.
**Networks:** the picture transformer's size (7 blocks, 384 wide), 64 word pieces plus the class token, 4 networks with 55, 55, 55, 54 categories, different random starts. Word pieces learned from AG News (on disk, belongs to none of the networks), about 2,000 of them, because four shrunk networks each carry their own word table and it must fit in one normal network's storage. Copies of the code, the picture files are not touched.
**Stop lines, in this order:**
1. Raw text first: the best plain word-count reader with 5,000 true labels, on the same piece of text the networks see. Above 90: no room to show anything, stop.
2. The sound gate, unchanged: with the same 5,000 labels a reader on the trained networks' signals must beat both untrained networks and raw text by at least 5 points. If not, stop.
**Only then the join.** Practice set 1, exactly two readings: the picture one (last layer, 128/10) and the sound one (every layer, 128/4, plain final layer). One look, share .19, no extra looks. The better one must hold on practice set 2: at least 5 points ahead of KF with the same help. Then three fresh sets, scored once.
**KD on text** would be a new KD run. Aldo said no new KD versions, so without his yes the text claim ends at "ahead of KF".

**Text, second try: CLOSED (01:57).** Stop line 2 failed on practice set 1 (trained 82.9, raw text 85.0). No join, no KF, no third dataset. Reported as a miss next to 20 Newsgroups.

**FRESH PICTURE NETWORKS STARTED, 26 Dec 2026, 03:00.** All conditions written before were met: 4-network recipe frozen and passed on set 2, 6-network setting kept 99% of all six (needed 90%). Sets 31, 32, 33 with 4 and 6 networks, same training as the practice networks, 30 runs, chainY.sh. They only save files. No recipe number may change from here on because of anything seen in these sets, and the test pictures stay closed until everything is trained and the freeze file is written.
Leftover KD jobs that had not started wait behind them (none cancelled).

---

**WHICH KD COUNTS, AND HOW CLAIM B IS READ. Written 26 Dec 2026, 16:37.** Seen when written: KD taught with 5,000 UNRELATED pictures (CIFAR-10 training pictures, 23,400 steps, warm start) ends at **56.3 plain** on practice set 1, against 54.2 for the KD taught with the pile and 54.1 for the plain join. NOT seen: that KD with the grouping step or with six looks, any fresh set.
1. **The strongest KD is now this one** (my rule of 25 Dec: practice set 1 picks one strong KD by its score). It is not a new version, it was queued since 25 Dec. Leaving it out would make "strongest KD" untrue. The fresh sets get: the authors' KD, this one (vitkd.py, SRC=cifar10 FEW=5000 STEPS=23400, strongwarm), and the pile-taught strong KD as a second, same-data row, trained last. Claim B is judged against the strongest one, named here, not picked after the test.
2. **Claim B has two readings, both always printed, 4 and 6 networks apart. Mark for each: average over the three fresh sets within 2 points of KD, or ahead.**
   - (i) plain join against plain KD. This is the claim as first written. On practice it is 54.1 against 56.3, just OUTSIDE the mark, so I expect it may be missed.
   - (ii) the frozen recipe (4 networks: grouping and extra looks, average work at most 1.00; 6 networks: grouping, one look) against KD with the same grouping step, one look. This reading was fixed AFTER seeing 56.3 and before seeing that KD with grouping, and the report says so.
   - A pass on (ii) never hides a miss on (i). Six looks for everyone stay as rows marked over budget.
3. **Said with it:** this KD sees 5,000 unrelated pictures and, for its grouping table, the pile, so more pictures than the join. It also takes about 23,400 training steps. Neither is a reason to drop it.
4. **No reaction:** whatever the scores with help turn out to be, no number of the recipe changes, and no KD on pile plus unrelated pictures is added.
5. Claims A (against KF) and C (dropped) stay as they are.

---

**HOW THE FINAL SCORES ARE READ. Written 27 Dec 2026, 13:06, before any fresh set or test picture was scored.** Nothing in the recipe or the marks changes, this only settles details that were still open.
1. **code/claims.py reads the marks from the saved answers.** Claim A: the plain join against the better of the two KF versions, picked PER SET (harder for my side), ahead on all three sets and by at least 5 on average; and the same against the published 41.4 (4) and 34.7 (6). Claim B: readings (i) and (ii) as written on 26 Dec, average difference of -2.0 or better, not rounded. Each claim is said for 4 and for 6 networks apart. Grouping counts as a gain only if ahead on all three sets and by 2 on average.
2. **The +- next to an average** comes from the pictures only: a picture's three answers are averaged first, because all sets are scored on the same 10,000 pictures. It leaves out the differences between training runs, so the three sets are always printed too.
3. **Order:** (a) the last KD networks finish; (b) dry run (vitfinal.py dry) of all six sets on the unlabeled pile with made-up labels, and drycheck.py, which only asks whether every file loads, is finite and mostly agrees with all networks together; (c) freeze; (d) FINAL, once; (e) claims.py.
4. **What a bad dry run may lead to:** only a file that did not load, has broken numbers, or clearly fell apart is looked into, and what was wrong is written down. A rival that is merely weak or strong stays as it is.
5. **If the final run stops halfway** (power, crash), it goes on with the same locked files and only the sets not scored yet. Every opening is written with its time in runs/final_answers.OPENED.txt.

---

**THE FREEZE, text written 27 Dec 2026, 17:11, before the dry run was read and before any fresh set or test picture was scored.** Aldo's yes for the test pictures, for the final score only: 25 Dec 2026, 13:51.
1. **Sets:** 31, 32, 33, each with 4 and with 6 networks (30 networks, one start each, none left out or trained again). All six are scored and all six are reported.
2. **Joined, one look:** share .19, 256 directions, mix .3 (4 networks); share .16, 208 directions, mix .3 (6 networks); own scores as they are. With grouping: PACIL's mixture, 128 directions, softness 10, from the 5,000 pile pictures.
3. **Joined, extra looks:** share .12, 176 directions, mix .3, grouping 128/10, looks one at a time in the fixed order, cut-off by five-fold on the pile at .98 average work, budget guard at 1.00. Part of the main recipe for 4 networks only; for 6 it is shown beside it.
4. **Rivals, each plain, with its own grouping table, and with six looks over budget:** KF-Gradient without labels in two versions; the authors' KD; the strongest KD I could train (5,000 unrelated pictures, 23,400 steps, warm start); the strong KD taught with the pile. All networks together at full size in both readings.
5. **Not run, and said so:** FS-Merge.
6. **Which files and which code count:** runs/FROZEN.json holds a fingerprint of every file and of vitfinal.py, bare.py, vitdata.py and vit.py. claims.py reads the marks afterwards; its fingerprint is written here at the freeze.
7. After this nothing is trained, joined or chosen again for these sets, whatever the scores are.

**FOUR ADDITIONS TO THE FREEZE, written 27 Dec 2026, 17:13 after a second opinion, no fresh score and no test picture seen.**
1. **The words "strongest KD".** The strongest KD was picked on practice set 1, with 4 networks only. No KD was ever scored with 6. The marks of claim B stay on the KD named on 26 Dec, but the words "strongest KD" are used for 4 or for 6 networks only if the reading also holds against whichever of my three KDs scores highest there. claims.py prints both.
2. **Where reading (ii) for 4 networks is not even-handed.** My rule of 25 Dec 18:23 says help that is not tied to joining (shrinking to free up work, more looks) is offered to the strongest KD too. It was not offered in full: KD gets one look at full size, or six looks over budget, never a shrunk KD with extra looks inside the average budget. On practice the whole lead of +0.9 comes from the extra looks; with one look for both it is -0.6. So reading (ii) for 4 networks is only ever called "level", never "ahead", and the line "one look for both" always stands beside it. A shrunk KD with extra looks can still be tried later on practice sets, without the test pictures.
3. **Saving.** The answers are written to a second file first and then swapped in, so a power cut during saving cannot destroy the sets already scored.
4. **If the final run stops on an error in the code** (not on power), only the line that stops may be changed. The change is written down here, the files keep their fingerprints, the code gets a new one, and only the sets not scored yet are run.

**FROZEN 27 Dec 2026, 17:40.** Dry run of all six sets: every file loads, nothing broken, every row nearly the same across the three sets (item 217). vitfinal.py after the safer saving: short dry run without a stop, and all known scores of practice set 1 again to the first decimal. No fresh score seen, test pictures closed. Fingerprints (sha256):
- FROZEN.json a9a55a5a8f5edf93543d98ace649d8bb224a7b18ca7eab082403d24039009a74
- claims.py 5fa2c68dadd094e1532525d7497f70d80db4296f2bb980b9100a1cab1de8dc9a
- lib.py 21909a020d4e7e3b8fe271c422d340d4b52bca397fc497b5edce5f40686b3cd4
- vitsq.py 8b7334e6cd0beb62eb53f709ac901a57c2c2ca0014e8f128f9efc6a348766b03
- vitfinal.py ae977ae7bd2e842492f59beee1b533ebb65f47703108ab7f3fd8cf4e673a0f3d
- bare.py 2f94e63fb0643efcb88c3672b59002f07fa048812809d8e63b73a7e371e36331
- vitdata.py 6503d4b85c6864013d6a8754c29130e0a6a119c8097b92c281594a8060b5dd31
- vit.py 965d76c5cecb6f91db5bf779b4800716507503e06f27b256b99f6a21001f458d

**OPENED AND SCORED ONCE, 27 Dec 2026, 17:41 to 18:07.** Result in FINDINGS item 218. Marks: A passed for 4 and 6; B (i) passed for 4, missed for 6 (-2.22); B (ii) passed for 4 and 6. The CIFAR-100 test pictures are used up: no recipe, reading or rival may be chosen on them from here on.

---

**STRONG KD ON THE FINAL SOUND SETS 21, 22, 23. Written 27 Dec 2026, 22:16, before any of these KD networks was trained.** Aldo's yes for this run: 27 Dec 2026, evening. It is ADDED AFTERWARDS: the joined scores (91.7 | 90.5 | 90.4) have been known since 25 Dec, and the paper says so.
1. **What is run:** soundkd.py exactly as on practice sets 1 and 2 (item 205), teacher "every" (the best label-free guesses of the ten full-size networks), warm start and random start, 600 rounds, one run each, 6 networks in all. The only code change is that sets 21 to 23 are allowed. The raw-taught KD is left out: it was the weaker one on both practice sets.
2. **What the joined side is:** the frozen networks of 25 Dec and the frozen reading (every layer, 128 directions, softness 4, raw start, then the ridge final layer). Nothing on that side is fitted again or changed. Its answers are worked out once more from the saved networks, only to get the +-; they must give 91.7 | 90.5 | 90.4 again (within 0.1), otherwise the difference is looked into first.
3. **Reading, the hardest for my side:** on each set, KD counts with the best of all its versions (two starts, each plain, with grouping, and with grouping and final layer), picked after seeing the scores. The lead is joined minus that, in points, unrounded.
4. **Words:** "ahead" only if the average lead is at least 2.0 and it is ahead on all three sets. "Behind" if the average is -2.0 or lower, or KD is ahead on all three sets by more than twice the +- of each. Everything else is "level", with the three numbers printed. The five practice and final sets are never averaged together.
5. **Whatever comes out goes into the paper,** in the summary, the sound section, the table, the chart and the limits. If KD wins, the 90.9 stays as a result but no longer without the KD score beside it.
6. **No second try.** No KD setting is changed after a score is seen. A run that crashes is started again with the same settings and seed. A KD network that clearly fell apart (under 50) is reported as such and not replaced.

**CORRECTION TO THIS RULE, 27 Dec 2026, 22:19, still before any of these KD networks was trained.** Rebuilding the joined answers showed that the frozen reading of 25 Dec is a little richer than the one used in the practice comparison with KD (item 205): its grouping reads every layer's averages, and its final layer reads the averages AND how much each signal varies. So KD gets that version too, next to the plainer one from practice. KD now counts with the best of EIGHT versions per set (two starts, each: plain, grouping, final layer on averages, final layer on averages and spread). The joined side stays the frozen one. The first try at rebuilding the joined answers used the wrong last layer and stopped on an error; no KD score existed.

**FS-MERGE ON PRACTICE PICTURES, rule written 28 Dec 2026, 01:09, before any score of it.** Okayed by Aldo, including the download of their code. Code read: github.com/idankinderman/fs_merge, commit 53a74b4, no license named, so their files stay out of any release. Paper: 2410.01483.
- **Where:** practice set 1, 4 networks, the 5,000 scoring pictures the KD rows were read on. Never sets 31 to 33, never the CIFAR-100 test pictures. Already known there: joined 54.1 plain, 56.7 with grouping, 58.1 to 58.2 with extra looks; strongest KD 56.2 and 57.3; pile KD 54.2 and 56.1.
- **What it is:** a TRAINED rival. It stands beside KD, not beside the rows without training.
- **Port:** their merge and unmerge matrices (one number per unit plus low rank 24, their setting for groups of four), start from network 1 ("first", their best), AdamW, weight decay .001, batch 128, warm-up and cosine. Adjusted to these networks: this network's attention scale, the merge before the second GELU, no LayerNorm after the patches, the normalized class signal as the thing to rebuild, own-category heads folded into one 100-way head.
- **Versions, all named now:** (A) every network's signals for every pile picture; (B) the same on the 5,000 unrelated CIFAR-10 pictures, because that made the strongest KD; (C) the authors' own loss, which must be TOLD which network each pile picture belongs to. C gets information nobody else has, so it is shown but does not count as the same rules.
- **Training:** learning rate from a short run of A (3,900 steps) at .0001, .001 and .003, best score on the practice scoring pictures. Then A, B and C with 600 rounds (23,400 steps) and the changed copies of the strong KD (no CutMix for C, since a mixed picture has two owners).
- **Reading:** each version plain and with the grouping step from the pile. The better of A and B counts. "Ahead" or "behind" needs 2.0 points, less is "level". One practice set, one run per version: it is reported as exactly that, whichever way it goes, added after the final score.
- **Checks before training:** at step 0 the folded network gives network 1's signals; my folding equals theirs on random numbers; the folded network has exactly 6,303,460 numbers.
- **CHANGE, 28 Dec 02:38, after A had failed and before any other long run.** The short trial gave 39.1 at .001, 40.8 at .003 and 21.4 at .0001, so A ran at .003. With the long schedule it blew up: 35.8 at round 50, 0.9 at round 100, no number at all at round 200. That is a wrong setting of mine (the trial was too short to show it), not a result of FS-Merge, and it is not counted against it. New: A runs twice, at .001 as planned otherwise, and at .003 with the step size capped (gradient norm 1.0, a switch in the authors' code that is off in their examples). A run stops and counts as blown up if its score falls more than 10 points under its own best. The better A sets the learning rate and the cap for B and C. The better of all A and B runs counts. Everything else stays, and the failure is reported.
- **RESULT, 28 Dec, 08:03.** A 44.8 plain, 48.6 with grouping, B 41.3 and 44.9, C 47.1 and 49.6 (does not count). The joined network is AHEAD (9.3 and 8.1, needed 2.0). The .003 run with the gradient limit broke down like the one without it. "Step size capped" above is the wrong name: it is a limit on the gradient, and with AdamW that does not limit the step. FINDINGS 232.
