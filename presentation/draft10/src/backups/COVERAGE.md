# Which slide answers which question

Made by `src/backups/make_coverage.py`.

## Coarse retrieval (slides 64–86)

| Slide | Question |
|---|---|
| 64 | Coarse runs three searches: is the extra complexity worth it? |
| 65 | Why is token search the main search, not BoQ + MegaLoc? |
| 66 | How was token search's adapter (W) trained, and did it help? |
| 67 | What if the logged heading or height is wrong? |
| 68 | Can look-alike ground make token search send a wrong far place? |
| 69 | Why hand fine matching up to 30 places, not fewer or more? |
| 70 | Does coarse work on low (100 m) and high (2 km) photos? |
| 71 | Were coarse's hand-set settings fitted to d1 and d2? |
| 72 | Does the 6.1 bar on z hold outside d1 and d2? |
| 73 | Coarse is most of the board's time: could it be cheaper? |
| 74 | What else did we try in coarse, and why did it not ship? |
| 75 | What did earlier coarse pipelines try that did worse? |
| 76 | Where does coarse fail, and what happens to those photos? |
| 77 | Is the hit rule too generous? |
| 78 | What if the given position is more than 5 km off? |
| 79 | Are we allowed to use these models and data? |
| 80 | Why DINOv2-B, read at block 9, and not another network? |
| 81 | Why BoQ + MegaLoc and CFOG for the other two searches? |
| 82 | Why use BoQ and MegaLoc together, and not just one? |
| 83 | Why merge the searches by rank, and not by their scores? |
| 84 | So fast over 79 km²: which positions do you skip? |
| 85 | What if the true spot falls at the edge of the crop? |
| 86 | The compass points to magnetic north. Does that matter? |

## Fine matching (slides 88–108)

| Slide | Question |
|---|---|
| 88 | Why LoFTR, and not RoMa? |
| 89 | Why drop LoFTR's own refinement step? |
| 90 | Did fine-tuning also raise the count on wrong places? |
| 91 | Why switch matchers at 1 km, and not higher or never? |
| 92 | Can stopping at 322 pairs lock onto the wrong place? |
| 93 | Do the safety checks ever throw away a right match? |
| 94 | When LoFTR finds nothing, why not try a second matcher? |
| 95 | Why match window by window, and not the whole crop at once? |
| 96 | Why plain RANSAC with an 8-pixel limit, and can its fit be trusted? |
| 97 | Where does fine matching fail? |
| 98 | Which numbers in fine matching are hand-set, and what if they are off? |
| 99 | Were the matchers trained on the flights you test them on? |
| 100 | The median error is 21 m above 2 km. Does accuracy collapse? |
| 101 | At 2 km, 1σ is 3 photo pixels. How does an 8-pixel grid reach that? |
| 102 | Does fine-tuning on the map make the matcher accept wrong places? |
| 103 | Why retrain the low adapter itself, and not add a LoRA beside it? |
| 104 | Why synthetic thermal looks, and not plain map crops? |
| 105 | How long do we train, and how many seeds? |
| 106 | Does the gain hold on real thermal flights, and far from the test photos? |
| 107 | How are the training views made? |
| 108 | Does the fine-tune fit before the test, and does it slow the Jetson? |

## Abstention (slides 110–128)

| Slide | Question |
|---|---|
| 110 | Can a wrong place reach the acceptance bar? |
| 111 | Why a bar of 145 pairs, and does a higher count mean a surer answer? |
| 112 | Why does the veto fire at half, and not some other share? |
| 113 | Which answer rules earn their place? |
| 114 | How many right answers do we give up by saying “no match”? |
| 115 | “No wrong answers”: how sure can you be? |
| 116 | Why fixed rules, and not a learned model that decides when to answer? |
| 117 | What happens over bare ground, or through haze and cloud? |
| 118 | Is staying silent just gaming the score? |
| 119 | Why ask for 1.5 times more pairs below 1 km? |
| 120 | Will a bar of 145 hold on a camera and map you have not seen? |
| 121 | Going 30 places deep: doesn't that invite wrong answers? |
| 122 | If coarse is already sure, why run fine matching at all? |
| 123 | Answers rescued from below the bar: isn't that how wrong ones get in? |
| 124 | You send an answer before every place is checked. What if it is wrong? |
| 125 | Crop rows and streets repeat. Can a match slip by one row? |
| 126 | What do your wrong answers look like? |
| 127 | At which heights do you stay silent? |
| 128 | “True place removed”: how is that test built, and is it fair? |

## Answer correction (slides 130–134)

| Slide | Question |
|---|---|
| 130 | PnP gives a camera position too. Why not use it? |
| 131 | What if the ground is hilly, or heights use another zero level? |
| 132 | How much rests on the drone's tilt, height and lens readings? |
| 133 | How far do you trust the match's tilt, and can it make an answer worse? |
| 134 | Why does d2 score lower than d1? |

## Data and preprocessing (slides 136–149)

| Slide | Question |
|---|---|
| 136 | The test map is Cartosat-3. Why should your results carry over? |
| 137 | Why one brightness stretch for the whole map? |
| 138 | A photo between two zoom levels: is it matched at the wrong scale? |
| 139 | Your board ran an 890 km² map. Will 10,000 km² still fit in memory? |
| 140 | If the map itself is a few metres off, how do you know? |
| 141 | Heat looks different at night. Does it work day and night? |
| 142 | The HyTES photos are rendered. Do they count as evidence? |
| 143 | What if the map is years older than the flight? |
| 144 | Why not turn the map into a thermal picture first? |
| 145 | How do you know your own data is right? |
| 146 | The compression is fitted on the test map itself. Is that allowed? |
| 147 | What if the map has blank areas, or spans two UTM zones? |
| 148 | Preprocessing a big map takes hours. Does it finish in time? |
| 149 | 68 GB of BoQ + MegaLoc fingerprints: are they worth the space? |

## Edge: Jetson Orin NX (slides 151–168)

| Slide | Question |
|---|---|
| 151 | From 0.884 to 0.967: was that speed, or a different algorithm? |
| 152 | Do the speed-ups change the answers? |
| 153 | Does the fused transformer change the answers? |
| 154 | Are your GPU kernels correct, and what if one does not compile? |
| 155 | How are the GPU kernels built and run? |
| 156 | Best-cell search: how does the kernel avoid the copy? |
| 157 | Fused LoFTR layer: which steps are merged? |
| 158 | Map transformed once: how is it shared? |
| 159 | Where does one matching window spend its time on the Jetson? |
| 160 | Can the same photo get a different answer on a second run? |
| 161 | Why not simply use TensorRT? |
| 162 | Does the time hold for every photo, not just the median? |
| 163 | What if a photo hangs, or the engine crashes mid-test? |
| 164 | The small Jetson scores higher than the A100. How can that be? |
| 165 | Does the Jetson slow down or overheat over a long run? |
| 166 | Same code on a different machine: did anything change? |
| 167 | Fine matching starts before the vote is done. Is that work wasted? |
| 168 | Photos come from one flight. Why not use the previous position? |

## Answered inside another slide

| Question | Slide |
|---|---|
| What did PCA cost? | 74 |
| Is the search exhaustive? | 84 |
| Is threaded RANSAC still the same? | 152 |
| How much does each rescue add? | 113 |
| Are the board's no-matches time-outs? | 162 |
| Has it run above 1 km on the board? | 162 |
| Do training and test ground overlap? | 99 |
| What if there is no terrain map? | 131 |
