"""Clear, short labels for the section question lists (13 Dec): a plain phrase that names the topic and the question.
The slide keeps its full question (also shown on hover). usage: python3 short_labels.py <deck dir>"""
import re, sys, os
L = {
# 1 Coarse retrieval
"Coarse runs three searches": "Is running three searches worth it?", "What does each coarse part add": "What each coarse search adds",
"Why is token search the main search": "Why token search leads, not BoQ + MegaLoc", "How was token search's adapter": "Token search’s adapter: training and gain",
"What if the logged heading or height is wrong": "If the logged heading or height is wrong", "What do the 18 photo versions": "The 18 photo versions: what they fix",
"Can look-alike ground": "Can look-alike ground far away fool it?", "Why hand fine matching up to 30 places": "Why send 30 places to fine matching",
"Does coarse work on low": "Does coarse work at 100 m and at 2 km?", "Does the right place reach fine matching": "How often the right place reaches fine matching",
"Does the 6.1 bar on z": "Does the confidence bar carry over to new flights?", "Coarse is most of the board's time": "Coarse takes most of the time: could it be cheaper?",
"What else did we try in coarse": "Coarse ideas we tried and dropped", "What did earlier coarse pipelines": "Older coarse pipelines that did worse",
"Where does coarse fail": "Where coarse fails, and what happens next", "Is the hit rule too generous": "Is our hit rule too lenient?",
"What if the given position is more than 5 km off": "If the start position is over 5 km off", "Are we allowed to use these models": "Are we allowed these models and data?",
"Why DINOv2-B, read at block 9": "Why DINOv2-B, read at block 9", "Why BoQ + MegaLoc and CFOG": "Why BoQ + MegaLoc and CFOG as the other searches",
"Why use BoQ and MegaLoc together": "Why use both BoQ and MegaLoc", "What is BoQ": "What BoQ is, and how we use it",
"What is MegaLoc": "What MegaLoc is, and how it differs", "What is CFOG": "What CFOG is, and how we use it",
"Why merge the searches by rank": "Why merge the lists by rank, not score", "So fast over 79 km": "Which positions the search skips",
"What if the true spot falls at the edge": "If the true spot is at the edge of the crop", "The compass points to magnetic north": "Compass vs true north: does it matter?",
# 2 Fine matching
"Why LoFTR, and not RoMa": "Why LoFTR, not RoMa", "Why drop LoFTR's own refinement": "Why we drop LoFTR’s refinement step",
"How were the two matchers trained": "How our two matchers were trained", "Did fine-tuning also raise the count on wrong": "Does fine-tuning also boost wrong places?",
"Which fine-tuning rounds did not ship": "Fine-tuning rounds we did not ship", "Why switch matchers at 1 km": "Why switch matchers at 1 km",
"Can stopping at 322 pairs": "Can stopping early at 322 pairs mislead?", "Do the safety checks ever throw away": "Do our checks reject right matches?",
"When LoFTR finds nothing": "Why no second matcher when LoFTR fails", "Why match window by window": "Why match window by window",
"Why plain RANSAC": "Plain RANSAC with an 8-pixel limit: trustworthy?", "Where does fine matching fail": "Where fine matching fails",
"Which numbers in fine matching are hand-set": "Hand-set numbers in fine matching", "Which fine-matching settings did we keep": "Fine-matching settings kept and dropped",
"Are the Thermal-UAV, HyTES and NAIP test photos": "Are test photos kept out of training?", "The median error is 21 m above 2 km": "Error above 2 km: does accuracy collapse?",
"At 2 km, 1σ is 3 photo pixels": "How we beat the 8-pixel grid at 2 km", "Does fine-tuning on the map make the matcher accept": "Does map fine-tuning accept wrong places?",
"Why retrain the low adapter itself": "Why retrain the adapter, not add a LoRA", "Why synthetic thermal looks": "Why synthetic thermal training views",
"How long do we train": "Training length and number of seeds", "Does the gain hold on real thermal flights": "Does the gain hold on real flights?",
"How are the training views made": "How the training views are made", "Does the fine-tune fit before the test": "Does the fine-tune fit in time, or slow the Jetson?",
"Does fine-tuning on the map slow the Jetson": "Map fine-tuning: Jetson speed, real photos needed?",
# 3 Abstention
"Can a wrong place reach the acceptance bar": "Can a wrong place pass the bar?", "Why a bar of 145 pairs": "Why the bar is 145 matched pairs",
"Why does the veto fire at half": "Why the veto fires at half", "Which answer rules earn their place": "Which answer rules earn their place",
"How many right answers do we give up": "Right answers lost by staying silent", "How does it score on every set": "Scores on every set we have",
"“No wrong answers”: how sure": "How sure is “no wrong answers”?", "Why fixed rules, and not a learned model": "Fixed rules vs a learned decider",
"What else did we try for when to answer": "Other answer rules we tried", "What happens over bare ground": "Bare ground, haze and cloud",
"Is staying silent just gaming the score": "Is staying silent gaming the score?", "Why ask for 1.5 times more pairs": "Why a higher bar below 1 km",
"Will a bar of 145 hold on a camera": "Will the bar hold on a new camera or map?", "Going 30 places deep": "Do 30 places invite wrong answers?",
"If coarse is already sure, why run fine": "Why run fine matching when coarse is sure", "Answers rescued from below the bar": "Answers rescued from below the bar",
"You send an answer before every place is checked": "Answering before every place is checked", "Crop rows and streets repeat": "Repeating rows: can a match slip one row?",
"What do your wrong answers look like": "What our wrong answers look like", "At which heights do you stay silent": "At which heights we stay silent",
"“True place removed”: how is that test built": "The “true place removed” test: is it fair?",
# 4 Answer correction
"How do we turn a match into the final latitude": "From a match to latitude and longitude", "Which correction parts earn their place": "Which correction parts earn their place",
"PnP gives a camera position too": "Why not use PnP’s camera position", "What if the ground is hilly": "Hilly ground and height zero levels",
"How much rests on the drone's tilt": "How much rests on tilt, height and lens readings", "How far do you trust the match's tilt": "How far we trust the match’s tilt",
"Which version of the match's tilt": "Which tilt version we kept", "Why does d2 score lower than d1": "Why d2 scores lower than d1",
# 5 Data and preprocessing
"The test map is Cartosat-3": "Will results carry over to Cartosat-3?", "Why one brightness stretch": "Why one brightness stretch for the whole map",
"A photo between two zoom levels": "Photos between two zoom levels", "Your board ran an 890 km² map": "Will 10,000 km² fit in memory?",
"If the map itself is a few metres off": "If the map itself is a few metres off", "Heat looks different at night": "Does it work day and night?",
"The HyTES photos are rendered": "Do rendered HyTES photos count as evidence?", "What if the map is years older": "If the map is years older than the flight",
"Why not turn the map into a thermal picture": "Why not turn the map thermal first", "How do you know your own data is right": "How we know our own data is right",
"The compression is fitted on the test map": "Is fitting compression on the test map allowed?", "What if the map has blank areas": "Blank map areas and two UTM zones",
"Preprocessing a big map takes hours": "Does preprocessing finish in time?", "68 GB of BoQ + MegaLoc fingerprints": "Are 68 GB of fingerprints worth the space?",
"Could the map be compressed further": "Could the map be compressed further?",
# 6 Edge
"From 0.884 to 0.967": "0.884 → 0.967: faster, or a new algorithm?", "Which speed-ups did we keep or drop": "Speed-ups we kept and dropped",
"Do the speed-ups change the answers": "Do the speed-ups change the answers?", "Does the fused transformer change the answers": "Does the fused transformer change answers?",
"Are your GPU kernels correct": "Are our GPU kernels correct and safe?", "How are the GPU kernels built and run": "How our GPU kernels are built and run",
"Best-cell search: how does the kernel": "Best-cell search kernel: no copy", "Fused LoFTR layer": "Fused LoFTR layer: what is merged",
"Map transformed once": "Map transformed once, then shared", "Where does one matching window spend its time": "Where one window’s time goes on the Jetson",
"Can the same photo get a different answer": "Same photo, same answer on a rerun?", "Why not simply use TensorRT": "Why not just use TensorRT",
"How long does a photo take on the Jetson": "How long one photo takes on the Jetson", "Does the time hold for every photo": "Does the time hold for the slowest photos?",
"What if a photo hangs": "If a photo hangs or the engine crashes", "Does the 28.5 s stop throw away": "Does the 28.5 s cut-off lose right answers?",
"The small Jetson scores higher than the A100": "Why the Jetson scores above the A100", "Does the Jetson slow down or overheat": "Does the Jetson overheat on long runs?",
"Same code on a different machine": "Same code, another machine: any change?", "How do the GPU and CPU share the work": "How the GPU and CPU share the work",
"Fine matching starts before the vote is done": "Starting fine matching early: wasted work?", "Photos come from one flight": "Why not use the previous photo’s position",
# 7
"PnP math": "PnP math in detail", "How we blend metadata tilt and PnP tilt": "Blending the drone’s tilt with PnP’s tilt",
"How does BoQ fine-tuning work without rebuilding": "BoQ fine-tuning without rebuilding the map", "What if the test drone uses a different camera": "If the drone has a different camera or lens",
"How is the container built": "How the container is built, and its storage", "What would we improve next": "What we would improve next",
}
P = os.path.join(sys.argv[1], "index.html")
s = open(P, encoding="utf-8").read()
miss, n = [], 0
secs = re.findall(r"<section.*?</section>", s, re.S)
import html as H
def heading(num):
    m = re.search(r"<h2[^>]*>(.*?)</h2>", secs[num - 1], re.S)
    return re.sub(r"\s+", " ", H.unescape(re.sub(r"<[^>]+>", "", m.group(1)))).strip()
def row(m):
    global n
    full = heading(int(m.group(2)))
    hit = [v for k, v in L.items() if full.startswith(k)]
    if len(hit) != 1: miss.append(full); return m.group(0)
    n += 1
    return m.group(1) + f'<span title="{H.escape(full)}">{hit[0]}</span></a>'
s = re.sub(r'(<a href="#(\d+)"[^>]*><b [^>]*>\d+</b>)<span[^>]*>[^<]*</span></a>', row, s)
s = re.sub(r'(<a href="#\d+" onclick="event.stopPropagation\(\)" style="[^"]*?)font-size:23px(;line-height:1.25;border-top)', r'\1font-size:28px\2', s)
open(P, "w", encoding="utf-8").write(s)
print(P, "rows labelled:", n, "| no label:", miss)
