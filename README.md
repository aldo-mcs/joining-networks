# Joining finished neural networks

Aldo Cantu, East Aurora High School (Aurora, Illinois), Aperture Ind. Research  
Yuvraj Chothwani, Richard Montgomery High School (Gaithersburg, Maryland), Aperture Ind. Research

Code for the study [Joining finished neural networks without labels or training](https://netaperture.com/research/joining-networks/) (December 2026).

Several finished networks, each trained on different categories, are joined into one file. That file holds fewer numbers than one of the originals and does no more work on average. The join uses 5,000 unlabeled pictures and direct calculations. It uses no labels and takes no training steps. Afterwards the file sorts a picture among all categories, and nobody tells it which network should answer.

**How well it works** (percent right on the CIFAR-100 test pictures, average of three fresh sets):

| | 4 networks | 6 networks |
|---|---|---|
| Joined, plain | 56.4 | 49.6 |
| Joined + grouping | 58.5 | 52.3 |
| Joined + grouping + extra looks (average work) | 59.6 | 53.0 |
| Strongest network trained to copy the originals (KD) + grouping | 58.7 | 53.6 |
| KF-Gradient, a published joining method, plain | 44.8 | 40.4 |
| KF-Gradient + grouping | 46.8 | 42.5 |

**What it does not do:** with six networks the copy trained by KD is ahead. Extra looks keep the *average* work under one normal network, but a single hard picture can cost more. The parts of the method are known, and the paper names their sources. On text the networks did not pass our first check, so there is no text result.

**A simple rival, on practice pictures only** (added 30 December, not test scores): keep all four networks whole in 4 bits and let a small picker, trained without labels, choose which one answers. On practice set 2 it got 51.0%, with 1.07 times the file and 1.09 times the work of one normal network. The joined network got 58.6%, with 0.45 of the file and about the same work as one network. Rules, tables and limits are in `rules/RIVAL-RULES.md`.

## Try it

You need Python, PyTorch and NumPy. This test uses random networks and takes about a minute without a graphics card:

    python join_networks.py test

To join four trained networks:

1. Get the CIFAR-100 python version from [cs.toronto.edu](https://www.cs.toronto.edu/~kriz/cifar.html) and put its `train` file at `data/cifar-100-python/train`.
2. Get `practice-networks.zip` from this repository's [release page](https://github.com/aldo-mcs/joining-networks/releases) and unpack the four files into `runs/`.
3. Run one of these. An NVIDIA card with 6 GB is enough.

       python join_networks.py 1 4
       python join_networks.py 1 4 looks

They take about 3 and 4 minutes on a laptop card (RTX 3050) and should print:

| | Right, plain | With grouping | With extra looks | Numbers | Work |
|---|---|---|---|---|---|
| one look | 54.1 | 56.7 | | 0.732 | 0.760 |
| extra looks | | | 58.1 | | 0.977 on average |

These are practice pictures from the training file, so the scores differ from the table above. Another card can change the last digit: the first run of the last row, on the same card, gave 58.2.

For your own networks see the top of `join_networks.py`. It is written for one type of transformer (7 blocks, 384 wide, 12 heads, patches of 4), and the sizes are at the top of the file. Other types need their own version of steps 1 to 4.

## Check the numbers of the paper

    python make_tables.py

This rebuilds Tables 1, 2, 4, 5 and 6 from the saved answers in `results/`. It needs only NumPy and takes seconds.

## What is here

| | |
|---|---|
| `join_networks.py` | the picture method in readable form, with the step numbers of the paper |
| `compare_versions.py` | shows that the readable version and the research scripts give the same answers |
| `make_tables.py` | the paper's tables from the saved answers |
| `experiments/` | the scripts we ran |
| `rules/OPENING-RULES.md` | the rules, each written with its date before the scores it is about, and every later change |
| `rules/RIVAL-RULES.md` | the same for the 4-bit rival with a picker |
| `results/` | the picked category for each test picture, the sound scores, and the logs |

## Run the whole study again

All scripts are started from this folder. Times are for an RTX 3050 laptop card with 6 GB. `S` is the set and `K` the number of networks. Sets 1 and 2 are practice, 31 to 33 are the fresh ones.

| Result | Commands | Time |
|---|---|---|
| Train the networks | `experiments/vittrain.py S K W` for each network `W` = 0 to K−1 | 33 min each |
| Joined (Tables 1, 2) | `experiments/vitjoin.py S K` | 3 min |
| Joined, extra looks | `experiments/lookjoin.py S K` | 3 min |
| KF-Gradient | `experiments/kfgrad.py S K mixed` | 12 min |
| Strongest KD | `experiments/vitkd.py S K strongwarm` with `SRC=cifar10 FEW=5000 STEPS=23400` set as environment variables | 90 to 115 min |
| KD from the pile | `experiments/vitkd.py S K strongwarm` | 90 to 115 min |
| KD, the KF authors' settings | `experiments/vitkd.py S K theirs` | 18 to 23 min |
| Grouping for a rival | `experiments/rivaltable.py S K NAME`, where `NAME` is its file in `runs/` without `.pt`, for example `vitkd_31_4_strongwarm` | short |
| Practice score | `experiments/vitfinal.py practice strongwarm S K` | minutes |
| Final score | `experiments/vitfinal.py dry`, then `freeze`, then `FINAL` (see the top of the file) | minutes |
| Few pictures | `experiments/fewpics.py 100 500 2000` | 1 min each |
| 4-bit rival with a picker, sets 1 and 2 | `experiments/rival.py bank 1 200`, `train 1 pile S,M`, `train 1 both S,M`, `train 1 both L`, `score 1`, then `bank 2 200`, `train 2 both S,M`, `score 2`. It needs the trained networks and the files of `lookjoin.py` | 2 hours |
| Its checks | `experiments/rival.py check`. It also needs `vitfinal.py practice strongwarm S 4` for both sets, and `kdother.py vitkd_1_4_strongwarm_few5000cifar10` | 3 min |

Sound uses ten networks of three words each. Practice sets are 1 and 2, the fresh ones 21 to 23.

| Step | Commands |
|---|---|
| Prepare the recordings | `python -I experiments/soundprep.py ARCHIVE data/cache_sound.pt` for the training archive and `data/cache_sound_val.pt` for the validation archive, then `soundcodes.py` the same way into `data/codes_train.pt` and `data/codes_val.pt` |
| Train the ten networks | `experiments/train_only.py sound S` |
| Their signals | `experiments/fresh_signals.py S` (practice sets: `experiments/final.py sound S feats`) |
| Join and read (Table 5) | `experiments/final.py sound S run nolabels need`, then `experiments/read_once.py 21 22 23` |
| KF | `experiments/kfsound.py S` |
| Strong KD | `experiments/soundkd.py S table`, `experiments/soundkd.py S every warm`, the same with `random`, then `experiments/kdsoundfinal.py S join` and `kd` |

The text check: `textprep.py`, `textraw.py`, `texttrain.py`, `textgate.py`.

If you score the test pictures yourself, please do it as we did: fix everything first and open them once.

## Data

Nothing here contains other people's data. The sources:

- CIFAR-10 and CIFAR-100, python versions: [cs.toronto.edu](https://www.cs.toronto.edu/~kriz/cifar.html), into `data/cifar-10-batches-py/` and `data/cifar-100-python/`
- Speech Commands v0.02, training and validation archives, on [Hugging Face](https://huggingface.co/datasets/google/speech_commands) (CC BY 4.0)
- AG News, `train.parquet`, on [Hugging Face](https://huggingface.co/datasets/fancyzhx/ag_news), into `data/agnews/`
- DBPedia Classes, `DBPEDIA_train.csv`, on [Hugging Face](https://huggingface.co/datasets/DeveloperOats/DBPedia_Classes), into `data/dbpedia/`

## Good to know

- The scripts in `experiments/` are dense and were written for one computer (Windows, Python 3.14, PyTorch 2.16). `join_networks.py` is the one to read. The dates in the comments are ours.
- On a fresh set `kfgrad.py` ends with an error after saving its files, because its last line prints a practice score and fresh sets have no practice pictures. That is harmless.
- Before the one-time scorings we locked the scripts with fingerprints (SHA-256). Those of the picture scoring are in the rules. `bare.py`, `claims.py`, `vit.py` and `vitdata.py` still match. `vitsq.py` matches once its line ends are turned back into Windows ones. `lib.py` and `vitfinal.py` don't match, because we changed the folder names, and in `vitfinal.py` we also cut a private remark.
- The sound scripts were locked on 25 December. Since then, one line that saves the grouping table was added to `core.py`, and `theirs.py` now skips an empty group of pictures. Neither changes a sound score. `vitkd.py` was not locked. We removed two lines from it that let another job go first.
- Private remarks are cut from the rules, and the places are marked or shortened. The rules mention our working notes (`FINDINGS.md`, `MARKS.md`) and trial scripts that are not here.
- The measurement of how good the reading could get with true labels (59.1%) was made with trial scripts. Only its log is included (`results/logs/limitrich.log`).
- Our version of FS-Merge is not included, because it follows the authors' code, which names no license. Its logs are in `results/logs/`.
- `theirs.py`, `vit.py` and `kfgrad.py` rebuild parts of the [KF authors' code](https://github.com/AndrewSpano/model-fusion-via-retrofitting), which is under the MIT license. Their notice is in `LICENSE-retrofitting`.
- The grouping step is the mixture from [PACIL](https://arxiv.org/abs/2611.20937), written from the paper.

## License

MIT. See `LICENSE`.

AI was used to assist this study.
