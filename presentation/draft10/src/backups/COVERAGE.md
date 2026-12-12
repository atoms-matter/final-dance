# Which slide answers which question

Made by `src/backups/make_coverage.py`.

## Coarse retrieval (slides 18–42)

| Slide | Question |
|---|---|
| 18 | Coarse runs three searches: is the extra complexity worth it? |
| 19 | What does each coarse part add? |
| 20 | Why is token search the main search, not BoQ + MegaLoc? |
| 21 | How was token search's adapter (W) trained, and did it help? |
| 22 | What if the logged heading or height is wrong? |
| 23 | What do the 18 photo versions fix, and what do they break? |
| 24 | Can look-alike ground make token search send a wrong far place? |
| 25 | Why hand fine matching up to 30 places, not fewer or more? |
| 26 | Does coarse work on low (100 m) and high (2 km) photos? |
| 27 | Does the right place reach fine matching on every set? |
| 28 | Does the 6.1 bar on z hold on other flights? |
| 29 | Coarse is most of the board's time: could it be cheaper? |
| 30 | What else did we try in coarse, and why did it not ship? |
| 31 | What did earlier coarse pipelines try that did worse? |
| 32 | Where does coarse fail, and what happens to those photos? |
| 33 | Is the hit rule too generous? |
| 34 | What if the given position is more than 5 km off? |
| 35 | Are we allowed to use these models and data? |
| 36 | Why DINOv2-B, read at block 9, and not another network? |
| 37 | Why BoQ + MegaLoc and CFOG for the other two searches? |
| 38 | Why use BoQ and MegaLoc together, and not just one? |
| 39 | Why merge the searches by rank, and not by their scores? |
| 40 | So fast over 79 km²: which positions do you skip? |
| 41 | What if the true spot falls at the edge of the crop? |
| 42 | The compass points to magnetic north. Does that matter? |

## Fine matching (slides 44–67)

| Slide | Question |
|---|---|
| 44 | Why LoFTR, and not RoMa? |
| 45 | Why drop LoFTR's own refinement step? |
| 46 | How were the two matchers trained? |
| 47 | Did fine-tuning also raise the count on wrong places? |
| 48 | Which fine-tuning rounds did not ship, and why? |
| 49 | Why switch matchers at 1 km, and not higher or never? |
| 50 | Can stopping at 322 pairs lock onto the wrong place? |
| 51 | Do the safety checks ever throw away a right match? |
| 52 | When LoFTR finds nothing, why not try a second matcher? |
| 53 | Why match window by window, and not the whole crop at once? |
| 54 | Why plain RANSAC with an 8-pixel limit, and can its fit be trusted? |
| 55 | Where does fine matching fail? |
| 56 | Which numbers in fine matching are hand-set, and what if they are off? |
| 57 | Which fine-matching settings did we keep, and which did we drop? |
| 58 | Are the Thermal-UAV, HyTES and NAIP test photos kept out of training? |
| 59 | The median error is 21 m above 2 km. Does accuracy collapse? |
| 60 | At 2 km, 1σ is 3 photo pixels. How does an 8-pixel grid reach that? |
| 61 | Does fine-tuning on the map make the matcher accept wrong places? |
| 62 | Why retrain the low adapter itself, and not add a LoRA beside it? |
| 63 | Why synthetic thermal looks, and not plain map crops? |
| 64 | How long do we train, and how many seeds? |
| 65 | Does the gain hold on real thermal flights, and far from the test photos? |
| 66 | How are the training views made? |
| 67 | Does the fine-tune fit before the test, and does it slow the Jetson? |

## Abstention (slides 69–89)

| Slide | Question |
|---|---|
| 69 | Can a wrong place reach the acceptance bar? |
| 70 | Why a bar of 145 pairs, and does a higher count mean a surer answer? |
| 71 | Why does the veto fire at half, and not some other share? |
| 72 | Which answer rules earn their place? |
| 73 | How many right answers do we give up by saying “no match”? |
| 74 | How does it score on every set we have? |
| 75 | “No wrong answers”: how sure can you be? |
| 76 | Why fixed rules, and not a learned model that decides when to answer? |
| 77 | What else did we try for when to answer? |
| 78 | What happens over bare ground, or through haze and cloud? |
| 79 | Is staying silent just gaming the score? |
| 80 | Why ask for 1.5 times more pairs below 1 km? |
| 81 | Will a bar of 145 hold on a camera and map you have not seen? |
| 82 | Going 30 places deep: doesn't that invite wrong answers? |
| 83 | If coarse is already sure, why run fine matching at all? |
| 84 | Answers rescued from below the bar: isn't that how wrong ones get in? |
| 85 | You send an answer before every place is checked. What if it is wrong? |
| 86 | Crop rows and streets repeat. Can a match slip by one row? |
| 87 | What do your wrong answers look like? |
| 88 | At which heights do you stay silent? |
| 89 | “True place removed”: how is that test built, and is it fair? |

## Answer correction (slides 91–98)

| Slide | Question |
|---|---|
| 91 | How do we turn a match into the final latitude and longitude? |
| 92 | Which correction parts earn their place? |
| 93 | PnP gives a camera position too. Why not use it? |
| 94 | What if the ground is hilly, or heights use another zero level? |
| 95 | How much rests on the drone's tilt, height and lens readings? |
| 96 | How far do you trust the match's tilt, and can it make an answer worse? |
| 97 | Which version of the match's tilt did we keep? |
| 98 | Why does d2 score lower than d1? |

## Data and preprocessing (slides 100–114)

| Slide | Question |
|---|---|
| 100 | The test map is Cartosat-3. Why should your results carry over? |
| 101 | Why one brightness stretch for the whole map? |
| 102 | A photo between two zoom levels: is it matched at the wrong scale? |
| 103 | Your board ran an 890 km² map. Will 10,000 km² still fit in memory? |
| 104 | If the map itself is a few metres off, how do you know? |
| 105 | Heat looks different at night. Does it work day and night? |
| 106 | The HyTES photos are rendered. Do they count as evidence? |
| 107 | What if the map is years older than the flight? |
| 108 | Why not turn the map into a thermal picture first? |
| 109 | How do you know your own data is right? |
| 110 | The compression is fitted on the test map itself. Is that allowed? |
| 111 | What if the map has blank areas, or spans two UTM zones? |
| 112 | Preprocessing a big map takes hours. Does it finish in time? |
| 113 | 68 GB of BoQ + MegaLoc fingerprints: are they worth the space? |
| 114 | Could the map be compressed further? |

## Edge: Jetson Orin NX (slides 116–137)

| Slide | Question |
|---|---|
| 116 | From 0.884 to 0.967: was that speed, or a different algorithm? |
| 117 | Which speed-ups did we keep or drop? |
| 118 | Do the speed-ups change the answers? |
| 119 | Does the fused transformer change the answers? |
| 120 | Are your GPU kernels correct, and what if one does not compile? |
| 121 | How are the GPU kernels built and run? |
| 122 | Best-cell search: how does the kernel avoid the copy? |
| 123 | Fused LoFTR layer: which steps are merged? |
| 124 | Map transformed once: how is it shared? |
| 125 | Where does one matching window spend its time on the Jetson? |
| 126 | Can the same photo get a different answer on a second run? |
| 127 | Why not simply use TensorRT? |
| 128 | How long does a photo take on the Jetson? |
| 129 | Does the time hold for every photo, not just the median? |
| 130 | What if a photo hangs, or the engine crashes mid-test? |
| 131 | Does the 28.5 s stop throw away right answers? |
| 132 | The small Jetson scores higher than the A100. How can that be? |
| 133 | Does the Jetson slow down or overheat over a long run? |
| 134 | Same code on a different machine: did anything change? |
| 135 | How do the GPU and CPU share the work? |
| 136 | Fine matching starts before the vote is done. Is that work wasted? |
| 137 | Photos come from one flight. Why not use the previous position? |

## Answered inside another slide

| Question | Slide |
|---|---|
| What did PCA cost? | 30 |
| Is the search exhaustive? | 40 |
| Is threaded RANSAC still the same? | 118 |
| How much does each rescue add? | 72 |
| Are the board's no-matches time-outs? | 129 |
| Has it run above 1 km on the board? | 129 |
| Do training and test ground overlap? | 58 |
| What if there is no terrain map? | 94 |
