# Draft 4 outline

| # | Slide |
|---|---|
| 1 | Where was this photo taken? |
| 2 | This is all the drone sees |
| 3 | You have 30 seconds. Find it. |
| 4 | It was here |
| 5 | One thermal photo, a 5 km guess, 30 seconds |
| 6 | One wrong answer erases two perfect ones |
| 7 | Heat and daylight rarely look alike |
| 8 | One photo covers a field, or a whole town |
| 9 | First find the neighbourhood, then pin the point |
| 10 | Data |
| 11 | Real drone thermal covers one city, so we rendered the rest |
| 12 | Real heat starts the training, rendered heat widens it |
| 13 | Prepare |
| 14 | We take the map apart before the clock starts |
| 15 | Every photo is turned to look like the map |
| 16 | Terrain tells us how high the drone really is |
| 17 | Search |
| 18 | Five rankers search the circle in three different ways |
| 19 | Token search stops halfway, where heat still matches daylight |
| 20 | The map rises where it looks like our photo |
| 21 | Edge search ignores brightness and compares outlines |
| 22 | A place rises when several rankers agree |
| 23 | The right place is almost always on the shortlist |
| 24 | Match |
| 25 | Matching ties the photo to the map, point by point |
| 26 | It compares every patch with every patch |
| 27 | First we taught it heat: the Thermal-SAT base |
| 28 | From that base we grew two matchers |
| 29 | Each training step made the matches count for more |
| 30 | A match must look like a real photo to count |
| 31 | No match yet? We try harder, in four steps |
| 32 | Two places look right? We stay silent |
| 33 | Locate |
| 34 | The match gives us point G, where the camera looked |
| 35 | But a tilted drone looks sideways |
| 36 | Height and tilt give the step back |
| 37 | The match measures tilt too, so we blend both |
| 38 | On a real frame, the fix earns full score |
| 39 | Blending helps wherever the camera tilts |
| 40 | On the board |
| 41 | We cut the time per photo almost in half |
| 42 | The GPU and CPU stopped waiting for each other |
| 43 | One cache saved more than everything else |
| 44 | Results |
| 45 | 500 photos, each where it was taken |
| 46 | We got none of them wrong |
| 47 | On the drone’s computer it scores just as well |
| 48 | Unchanged, it carries over to other data |
| 49 | Where it still struggles |
| 50 | Everything, in one take |
| 51 | Found it. |
