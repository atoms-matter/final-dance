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

## Fine matching (slides 41–54)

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

## Abstention (slides 56–74)

| Slide | Question |
|---|---|
| 56 | Can a wrong place reach the acceptance bar? |
| 57 | Why a bar of 145 pairs, and does a higher count mean a surer answer? |
| 58 | Why does the veto fire at half, and not some other share? |
| 59 | Which answer rules earn their place? |
| 60 | How many right answers do we give up by saying “no match”? |
| 61 | “No wrong answers”: how sure can you be? |
| 62 | Why fixed rules, and not a learned model that decides when to answer? |
| 63 | What happens over bare ground, or through haze and cloud? |
| 64 | Is staying silent just gaming the score? |
| 65 | Why ask for 1.5 times more pairs below 1 km? |
| 66 | Will a bar of 145 hold on a camera and map you have not seen? |
| 67 | Going 30 places deep: doesn't that invite wrong answers? |
| 68 | If coarse is already sure, why run fine matching at all? |
| 69 | Answers rescued from below the bar: isn't that how wrong ones get in? |
| 70 | You send an answer before every place is checked. What if it is wrong? |
| 71 | Crop rows and streets repeat. Can a match slip by one row? |
| 72 | What do your wrong answers look like? |
| 73 | At which heights do you stay silent? |
| 74 | “True place removed”: how is that test built, and is it fair? |

## Answer correction (slides 76–80)

| Slide | Question |
|---|---|
| 76 | PnP gives a camera position too. Why not use it? |
| 77 | What if the ground is hilly, or heights use another zero level? |
| 78 | How much rests on the drone's tilt, height and lens readings? |
| 79 | How far do you trust the match's tilt, and can it make an answer worse? |
| 80 | Why does d2 score lower than d1? |

## Data and preprocessing (slides 82–95)

| Slide | Question |
|---|---|
| 82 | The test map is Cartosat-3. Why should your results carry over? |
| 83 | Why one brightness stretch for the whole map? |
| 84 | A photo between two zoom levels: is it matched at the wrong scale? |
| 85 | Your board ran an 890 km² map. Will 10,000 km² still fit in memory? |
| 86 | If the map itself is a few metres off, how do you know? |
| 87 | Heat looks different at night. Does it work day and night? |
| 88 | The HyTES photos are rendered. Do they count as evidence? |
| 89 | What if the map is years older than the flight? |
| 90 | Why not turn the map into a thermal picture first? |
| 91 | How do you know your own data is right? |
| 92 | The compression is fitted on the test map itself. Is that allowed? |
| 93 | What if the map has blank areas, or spans two UTM zones? |
| 94 | Preprocessing a big map takes hours. Does it finish in time? |
| 95 | 68 GB of BoQ + MegaLoc fingerprints: are they worth the space? |

## Edge: Jetson Orin NX (slides 97–114)

| Slide | Question |
|---|---|
| 97 | From 0.884 to 0.967: was that speed, or a different algorithm? |
| 98 | Do the speed-ups change the answers? |
| 99 | Does the fused transformer change the answers? |
| 100 | Are your GPU kernels correct, and what if one does not compile? |
| 101 | How are the GPU kernels built and run? |
| 102 | Best-cell search: how does the kernel avoid the copy? |
| 103 | Fused LoFTR layer: which steps are merged? |
| 104 | Map transformed once: how is it shared? |
| 105 | Where does one matching window spend its time on the Jetson? |
| 106 | Can the same photo get a different answer on a second run? |
| 107 | Why not simply use TensorRT? |
| 108 | Does the time hold for every photo, not just the median? |
| 109 | What if a photo hangs, or the engine crashes mid-test? |
| 110 | The small Jetson scores higher than the A100. How can that be? |
| 111 | Does the Jetson slow down or overheat over a long run? |
| 112 | Same code on a different machine: did anything change? |
| 113 | Fine matching starts before the vote is done. Is that work wasted? |
| 114 | Photos come from one flight. Why not use the previous position? |

## Answered inside another slide

| Question | Slide |
|---|---|
| What did PCA cost? | 28 |
| Is the search exhaustive? | 37 |
| Is threaded RANSAC still the same? | 98 |
| How much does each rescue add? | 59 |
| Are the board's no-matches time-outs? | 108 |
| Has it run above 1 km on the board? | 108 |
| Do training and test ground overlap? | 52 |
| What if there is no terrain map? | 77 |
