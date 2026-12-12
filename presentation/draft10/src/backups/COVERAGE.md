# Which slide answers which question

Made by `src/backups/make_coverage.py`.

## Coarse retrieval (slides 42–63)

| Slide | Question |
|---|---|
| 42 | Coarse runs three searches: is the extra complexity worth it? |
| 43 | Why is token search the main search, not BoQ + MegaLoc? |
| 44 | Did fine-tuning token search (adapter W) help? |
| 45 | What if the logged heading or height is wrong? |
| 46 | Can look-alike ground make token search send a wrong far place? |
| 47 | Why hand fine matching up to 30 places, not fewer or more? |
| 48 | Does coarse work on low (100 m) and high (2 km) photos? |
| 49 | Were coarse's hand-set settings fitted to d1 and d2? |
| 50 | Does the 6.1 bar on z hold outside d1 and d2? |
| 51 | Coarse is most of the board's time: could it be cheaper? |
| 52 | What else did we try in coarse, and why did it not ship? |
| 53 | What did earlier coarse pipelines try that did worse? |
| 54 | Where does coarse fail, and what happens to those photos? |
| 55 | Is the hit rule too generous? |
| 56 | What if the given position is more than 5 km off? |
| 57 | Are we allowed to use these models and data? |
| 58 | Why DINOv2-B inside token search, and not another network? |
| 59 | Why BoQ + MegaLoc and CFOG for the other two searches? |
| 60 | Why merge the searches by rank, and not by their scores? |
| 61 | So fast over 79 km²: which positions do you skip? |
| 62 | What if the true spot falls at the edge of the crop? |
| 63 | The compass points to magnetic north. Does that matter? |

## Fine matching (slides 65–78)

| Slide | Question |
|---|---|
| 65 | Why LoFTR, and not RoMa? |
| 66 | Why drop LoFTR's own refinement step? |
| 67 | Did fine-tuning also raise the count on wrong places? |
| 68 | Why switch matchers at 1 km, and not higher or never? |
| 69 | Can stopping at 322 pairs lock onto the wrong place? |
| 70 | Do the safety checks ever throw away a right match? |
| 71 | When LoFTR finds nothing, why not try a second matcher? |
| 72 | Why match window by window, and not the whole crop at once? |
| 73 | Why plain RANSAC with an 8-pixel limit? |
| 74 | Where does fine matching fail? |
| 75 | Which numbers in fine matching are hand-set, and what if they are off? |
| 76 | Were the matchers trained on the flights you test them on? |
| 77 | The median error is 21 m above 2 km. Does accuracy collapse? |
| 78 | At 2 km, 1σ is 3 photo pixels. How does an 8-pixel grid reach that? |

## Abstention (slides 80–98)

| Slide | Question |
|---|---|
| 80 | Can a wrong place reach the acceptance bar? |
| 81 | Is 145 a lucky number? |
| 82 | Why does the veto fire at half, and not some other share? |
| 83 | Which answer rules earn their place? |
| 84 | How many right answers do we give up by saying “no match”? |
| 85 | “No wrong answers”: how sure can you be? |
| 86 | Why fixed rules, and not a learned model that decides when to answer? |
| 87 | What happens over bare ground with little to match? |
| 88 | Is staying silent just gaming the score? |
| 89 | Why ask for 1.5 times more pairs below 1 km? |
| 90 | Will a bar of 145 hold on a camera and map you have not seen? |
| 91 | Going 30 places deep: doesn't that invite wrong answers? |
| 92 | If coarse is already sure, why run fine matching at all? |
| 93 | Answers rescued from below the bar: isn't that how wrong ones get in? |
| 94 | You send an answer before every place is checked. What if it is wrong? |
| 95 | Crop rows and streets repeat. Can a match slip by one row? |
| 96 | What do your wrong answers look like? |
| 97 | At which heights do you stay silent? |
| 98 | “True place removed”: how is that test built, and is it fair? |

## Answer correction (slides 100–104)

| Slide | Question |
|---|---|
| 100 | PnP gives a camera position too. Why not use it? |
| 101 | What if the ground is hilly, or there is no terrain map? |
| 102 | How much of the accuracy rests on the drone's tilt reading? |
| 103 | Does blending in the match's tilt ever make an answer worse? |
| 104 | Why does d2 score lower than d1? |

## Data and preprocessing (slides 106–118)

| Slide | Question |
|---|---|
| 106 | The test map is Cartosat-3. Why should your results carry over? |
| 107 | Why one brightness stretch for the whole map? |
| 108 | A photo between two zoom levels: is it matched at the wrong scale? |
| 109 | Your board ran an 890 km² map. Will 10,000 km² still fit in memory? |
| 110 | If the map itself is a few metres off, how do you know? |
| 111 | Heat looks different at night. Does it work day and night? |
| 112 | The HyTES photos are rendered. Do they count as evidence? |
| 113 | What if the map is years older than the flight? |
| 114 | Why not turn the map into a thermal picture first? |
| 115 | How do you know your own data is right? |
| 116 | The compression is fitted on the test map itself. Is that allowed? |
| 117 | Preprocessing a big map takes hours. Does it finish in time? |
| 118 | 68 GB of BoQ + MegaLoc fingerprints: are they worth the space? |

## Edge: Jetson Orin NX (slides 120–129)

| Slide | Question |
|---|---|
| 120 | From 0.884 to 0.967: was that speed, or a different algorithm? |
| 121 | Do the speed-ups change the answers? |
| 122 | Why not simply use TensorRT? |
| 123 | Does the time hold for every photo, not just the median? |
| 124 | What if a photo hangs, or the engine crashes mid-test? |
| 125 | The small Jetson scores higher than the A100. How can that be? |
| 126 | Does the Jetson slow down or overheat over a long run? |
| 127 | Same code on a different machine: did anything change? |
| 128 | Fine matching starts before the vote is done. Is that work wasted? |
| 129 | Photos come from one flight. Why not use the previous position? |

## Answered inside another slide

| Question | Slide |
|---|---|
| What did PCA cost? | 52 |
| Is the search exhaustive? | 61 |
| Is threaded RANSAC still the same? | 121 |
| How much does each rescue add? | 83 |
| Are the board's no-matches time-outs? | 123 |
| Has it run above 1 km on the board? | 123 |
| Do training and test ground overlap? | 76 |
| What if there is no terrain map? | 101 |
