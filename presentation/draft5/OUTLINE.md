# Draft 5 outline

| # | Slide |
|---|---|
| 1 | Finding a thermal photo on a satellite map |
| 2 | Search wide, check closely, then locate |
| 3 | Data |
| 4 | Real drone photos are few and low, so we made the rest |
| 5 | A NASA flight becomes a drone photo in five steps |
| 6 | Prepare |
| 7 | The map becomes five products |
| 8 | Now let’s follow one photo |
| 9 | First we make the photo look like the map |
| 10 | Terrain sets the photo’s true scale |
| 11 | Coarse search |
| 12 | We look for the photo in three different ways |
| 13 | Token search compares patches with DINOv2 |
| 14 | It tries 18 versions of the photo |
| 15 | On our photo, one place stands out |
| 16 | Edge search compares outlines, not brightness |
| 17 | Whole-view search gives each view a fingerprint |
| 18 | Where they agree is where we look |
| 19 | The right place makes the shortlist 98% of the time, or better |
| 20 | Fine matching |
| 21 | We check the map window by window |
| 22 | Where does this patch belong? |
| 23 | Right pairs keep their pattern |
| 24 | Zoomed in, the pairs are real |
| 25 | One public model became two matchers |
| 26 | Our matchers are more accurate and faster |
| 27 | A match must also be physically possible |
| 28 | If nothing passes, we try harder, then stop |
| 29 | Two places look right? We stay silent |
| 30 | Locate |
| 31 | The photo’s centre is point G |
| 32 | A tilted drone looks sideways |
| 33 | Height and tilt give the step back |
| 34 | The match measures tilt too, so we blend both |
| 35 | Our photo lands 3 m from the truth |
| 36 | Over whole sets, blending wins |
| 37 | On the board |
| 38 | We cut the time per photo almost in half |
| 39 | The GPU and CPU stopped waiting for each other |
| 40 | Results |
| 41 | No wrong answers in any of the three |
| 42 | Where we lose points |
| 43 | Thank you |
