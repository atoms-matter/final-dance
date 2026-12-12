# Which slide answers which question

Made by `src/backups/make_coverage.py`.

## Coarse retrieval (slides 18–39)

| Slide | Question |
|---|---|
| 18 | Coarse runs three searches: is the extra complexity worth it? |
| 19 | Why is token search the main search, not BoQ + MegaLoc? |
| 20 | How was token search's adapter (W) trained, and did it help? |
| 21 | What if the logged heading or height is wrong? |
| 22 | Can look-alike ground make token search send a wrong far place? |
| 23 | Why hand fine matching up to 30 places, not fewer or more? |
| 24 | Does coarse work on low (100 m) and high (2 km) photos? |
| 25 | Were coarse's hand-set settings fitted to d1 and d2? |
| 26 | Does the 6.1 bar on z hold outside d1 and d2? |
| 27 | Coarse is most of the board's time: could it be cheaper? |
| 28 | What else did we try in coarse, and why did it not ship? |
| 29 | What did earlier coarse pipelines try that did worse? |
| 30 | Where does coarse fail, and what happens to those photos? |
| 31 | Is the hit rule too generous? |
| 32 | What if the given position is more than 5 km off? |
| 33 | Are we allowed to use these models and data? |
| 34 | Why DINOv2-B, read at block 9, and not another network? |
| 35 | Why BoQ + MegaLoc and CFOG for the other two searches? |
| 36 | Why merge the searches by rank, and not by their scores? |
| 37 | So fast over 79 km²: which positions do you skip? |
| 38 | What if the true spot falls at the edge of the crop? |
| 39 | The compass points to magnetic north. Does that matter? |

## Fine matching (slides 41–61)

| Slide | Question |
|---|---|
| 41 | Why LoFTR, and not RoMa? |
| 42 | Why drop LoFTR's own refinement step? |
| 43 | Did fine-tuning also raise the count on wrong places? |
| 44 | Why switch matchers at 1 km, and not higher or never? |
| 45 | Can stopping at 322 pairs lock onto the wrong place? |
| 46 | Do the safety checks ever throw away a right match? |
| 47 | When LoFTR finds nothing, why not try a second matcher? |
| 48 | Why match window by window, and not the whole crop at once? |
| 49 | Why plain RANSAC with an 8-pixel limit, and can its fit be trusted? |
| 50 | Where does fine matching fail? |
| 51 | Which numbers in fine matching are hand-set, and what if they are off? |
| 52 | Were the matchers trained on the flights you test them on? |
| 53 | The median error is 21 m above 2 km. Does accuracy collapse? |
| 54 | At 2 km, 1σ is 3 photo pixels. How does an 8-pixel grid reach that? |
| 55 | Does fine-tuning on the map make the matcher accept wrong places? |
| 56 | Why retrain the low adapter itself, and not add a LoRA beside it? |
| 57 | Why synthetic thermal looks, and not plain map crops? |
| 58 | How long do we train, and how many seeds? |
| 59 | Does the gain hold on real thermal flights, and far from the test photos? |
| 60 | How are the training views made? |
| 61 | Does the fine-tune fit before the test, and does it slow the Jetson? |

## Abstention (slides 63–81)

| Slide | Question |
|---|---|
| 63 | Can a wrong place reach the acceptance bar? |
| 64 | Why a bar of 145 pairs, and does a higher count mean a surer answer? |
| 65 | Why does the veto fire at half, and not some other share? |
| 66 | Which answer rules earn their place? |
| 67 | How many right answers do we give up by saying “no match”? |
| 68 | “No wrong answers”: how sure can you be? |
| 69 | Why fixed rules, and not a learned model that decides when to answer? |
| 70 | What happens over bare ground, or through haze and cloud? |
| 71 | Is staying silent just gaming the score? |
| 72 | Why ask for 1.5 times more pairs below 1 km? |
| 73 | Will a bar of 145 hold on a camera and map you have not seen? |
| 74 | Going 30 places deep: doesn't that invite wrong answers? |
| 75 | If coarse is already sure, why run fine matching at all? |
| 76 | Answers rescued from below the bar: isn't that how wrong ones get in? |
| 77 | You send an answer before every place is checked. What if it is wrong? |
| 78 | Crop rows and streets repeat. Can a match slip by one row? |
| 79 | What do your wrong answers look like? |
| 80 | At which heights do you stay silent? |
| 81 | “True place removed”: how is that test built, and is it fair? |

## Answer correction (slides 83–87)

| Slide | Question |
|---|---|
| 83 | PnP gives a camera position too. Why not use it? |
| 84 | What if the ground is hilly, or heights use another zero level? |
| 85 | How much rests on the drone's tilt, height and lens readings? |
| 86 | How far do you trust the match's tilt, and can it make an answer worse? |
| 87 | Why does d2 score lower than d1? |

## Data and preprocessing (slides 89–102)

| Slide | Question |
|---|---|
| 89 | The test map is Cartosat-3. Why should your results carry over? |
| 90 | Why one brightness stretch for the whole map? |
| 91 | A photo between two zoom levels: is it matched at the wrong scale? |
| 92 | Your board ran an 890 km² map. Will 10,000 km² still fit in memory? |
| 93 | If the map itself is a few metres off, how do you know? |
| 94 | Heat looks different at night. Does it work day and night? |
| 95 | The HyTES photos are rendered. Do they count as evidence? |
| 96 | What if the map is years older than the flight? |
| 97 | Why not turn the map into a thermal picture first? |
| 98 | How do you know your own data is right? |
| 99 | The compression is fitted on the test map itself. Is that allowed? |
| 100 | What if the map has blank areas, or spans two UTM zones? |
| 101 | Preprocessing a big map takes hours. Does it finish in time? |
| 102 | 68 GB of BoQ + MegaLoc fingerprints: are they worth the space? |

## Edge: Jetson Orin NX (slides 104–121)

| Slide | Question |
|---|---|
| 104 | From 0.884 to 0.967: was that speed, or a different algorithm? |
| 105 | Do the speed-ups change the answers? |
| 106 | Does the fused transformer change the answers? |
| 107 | Are your GPU kernels correct, and what if one does not compile? |
| 108 | How are the GPU kernels built and run? |
| 109 | Best-cell search: how does the kernel avoid the copy? |
| 110 | Fused LoFTR layer: which steps are merged? |
| 111 | Map transformed once: how is it shared? |
| 112 | Where does one matching window spend its time on the Jetson? |
| 113 | Can the same photo get a different answer on a second run? |
| 114 | Why not simply use TensorRT? |
| 115 | Does the time hold for every photo, not just the median? |
| 116 | What if a photo hangs, or the engine crashes mid-test? |
| 117 | The small Jetson scores higher than the A100. How can that be? |
| 118 | Does the Jetson slow down or overheat over a long run? |
| 119 | Same code on a different machine: did anything change? |
| 120 | Fine matching starts before the vote is done. Is that work wasted? |
| 121 | Photos come from one flight. Why not use the previous position? |

## Answered inside another slide

| Question | Slide |
|---|---|
| What did PCA cost? | 28 |
| Is the search exhaustive? | 37 |
| Is threaded RANSAC still the same? | 105 |
| How much does each rescue add? | 66 |
| Are the board's no-matches time-outs? | 115 |
| Has it run above 1 km on the board? | 115 |
| Do training and test ground overlap? | 52 |
| What if there is no terrain map? | 84 |
