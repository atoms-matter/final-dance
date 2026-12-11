# Team 5709 end-term deck: outline

Generated from `src/build.py`. Speaker notes are in the deck (press P).

| # | Slide |
|---|---|
| 1 | Finding a thermal photo on a satellite map |
| 2 | One thermal photo, a 5 km guess, 30 seconds |
| 3 | One wrong answer erases two perfect ones |
| 4 | Heat and daylight rarely look alike |
| 5 | One photo covers a field, or a whole town |
| 6 | First find the neighbourhood, then pin the point |
| 7 | **Part 01: Data** |
| 8 | Real drone thermal covers one city, so we rendered the rest |
| 9 | A NASA flight becomes a drone photo in five steps |
| 10 | Real heat starts the training, rendered heat widens it |
| 11 | **Part 02: Prepare** |
| 12 | All the heavy map work happens before the clock starts |
| 13 | Every photo is turned to look like the map |
| 14 | Terrain tells us how high the drone really is |
| 15 | **Part 03: Search** |
| 16 | Five rankers search the circle in three different ways |
| 17 | Token search stops halfway, where heat still matches daylight |
| 18 | Edge search ignores brightness and compares outlines |
| 19 | Whole-view search turns each view into one vector |
| 20 | A place rises when several rankers agree |
| 21 | If one place stands out, we check only that one |
| 22 | The right place is almost always on the shortlist |
| 23 | **Part 04: Match** |
| 24 | Matching ties the photo to the map, point by point |
| 25 | It compares every patch with every patch |
| 26 | First we taught it heat: the Thermal-SAT base |
| 27 | From that base we grew two matchers |
| 28 | Each training step made the matches count for more |
| 29 | A match must look like a real photo to count |
| 30 | No match yet? We try harder, in four steps |
| 31 | Two places look right? We stay silent |
| 32 | **Part 05: Locate** |
| 33 | The match gives us point G, where the camera looked |
| 34 | But a tilted drone looks sideways |
| 35 | Height and tilt give the step back |
| 36 | The match measures tilt too, so we blend both |
| 37 | On a real frame, the fix earns full score |
| 38 | Blending helps wherever the camera tilts |
| 39 | **Part 06: On the board** |
| 40 | We cut the time per photo almost in half |
| 41 | The GPU and CPU stopped waiting for each other |
| 42 | One cache saved more than everything else |
| 43 | **Part 07: Results** |
| 44 | 1,000 development photos, no wrong answers |
| 45 | On the drone’s computer it scores just as well |
| 46 | Unchanged, it carries over to other data |
| 47 | Where it still struggles |
| 48 | Thank you |
