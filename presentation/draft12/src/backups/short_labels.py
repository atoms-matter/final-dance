"""Short labels for the section question lists (13 Dec): each list row shows a few words, the slide keeps its full question.
usage: python3 short_labels.py <deck dir>. Rows are matched by the slide's full heading, so numbering does not matter."""
import re, sys, os
L = {
"Coarse runs three searches": "Three searches: worth it?", "What does each coarse part add": "What each part adds",
"Why is token search the main search": "Token search vs BoQ + MegaLoc", "How was token search's adapter": "Adapter W: training and gain",
"What if the logged heading or height is wrong": "Wrong heading or height", "What do the 18 photo versions": "The 18 photo versions",
"Can look-alike ground": "Look-alike ground", "Why hand fine matching up to 30 places": "Why 30 places",
"Does coarse work on low": "Low (100 m) vs high (2 km)", "Does the right place reach fine matching": "Right place reaches fine, per set",
"Does the 6.1 bar on z": "z bar 6.1 on other flights", "Coarse is most of the board's time": "Coarse time: could be cheaper?",
"What else did we try in coarse": "Tried in coarse, not shipped", "What did earlier coarse pipelines": "Earlier pipelines that did worse",
"Where does coarse fail": "Where coarse fails", "Is the hit rule too generous": "Is the hit rule generous?",
"What if the given position is more than 5 km off": "Start position over 5 km off", "Are we allowed to use these models": "Allowed models and data",
"Why DINOv2-B, read at block 9": "Why DINOv2-B, block 9", "Why BoQ + MegaLoc and CFOG": "Why BoQ + MegaLoc and CFOG",
"Why use BoQ and MegaLoc together": "Why both: BoQ + MegaLoc", "What is BoQ": "What BoQ is", "What is MegaLoc": "What MegaLoc is",
"Why merge the searches by rank": "Merge by rank, not score", "So fast over 79 km": "Positions skipped (79 km²)",
"What if the true spot falls at the edge": "True spot at the crop edge", "The compass points to magnetic north": "Magnetic north",
"Why LoFTR, and not RoMa": "LoFTR vs RoMa", "Why drop LoFTR's own refinement": "No LoFTR refinement step",
"How were the two matchers trained": "How the matchers were trained", "Did fine-tuning also raise the count on wrong": "Fine-tune: more pairs on wrong places?",
"Which fine-tuning rounds did not ship": "Fine-tune rounds not shipped", "Why switch matchers at 1 km": "Switch matchers at 1 km",
"Can stopping at 322 pairs": "Early stop at 322 pairs", "Do the safety checks ever throw away": "Checks dropping right matches",
"When LoFTR finds nothing": "A second matcher?", "Why match window by window": "Window by window",
"Why plain RANSAC": "RANSAC with 8 px", "Where does fine matching fail": "Where fine fails",
"Which numbers in fine matching are hand-set": "Hand-set numbers", "Which fine-matching settings did we keep": "Settings kept and dropped",
"Are the Thermal-UAV, HyTES and NAIP test photos": "Test photos kept out of training", "The median error is 21 m above 2 km": "Error above 2 km",
"At 2 km, 1σ is 3 photo pixels": "Accuracy at 2 km", "Does fine-tuning on the map make the matcher accept": "Map fine-tune and wrong places",
"Why retrain the low adapter itself": "Retrain adapter vs add LoRA", "Why synthetic thermal looks": "Synthetic thermal looks",
"How long do we train": "Training length and seeds", "Does the gain hold on real thermal flights": "Gain on real flights",
"How are the training views made": "How training views are made", "Does the fine-tune fit before the test": "Fine-tune time, Jetson speed",
"Can a wrong place reach the acceptance bar": "Wrong place passing the bar", "Why a bar of 145 pairs": "The 145-pair bar",
"Why does the veto fire at half": "Veto at half", "Which answer rules earn their place": "Which answer rules matter",
"How many right answers do we give up": "Right answers given up", "How does it score on every set": "Score on every set",
"“No wrong answers”: how sure": "“No wrong answers”: how sure?", "Why fixed rules, and not a learned model": "Rules vs a learned model",
"What else did we try for when to answer": "Other answer rules tried", "What happens over bare ground": "Bare ground, haze, cloud",
"Is staying silent just gaming the score": "Is silence gaming the score?", "Why ask for 1.5 times more pairs": "1.5× bar below 1 km",
"Will a bar of 145 hold on a camera": "The bar on a new camera or map", "Going 30 places deep": "30 places deep: more wrong?",
"If coarse is already sure, why run fine": "Fine matching when coarse is sure", "Answers rescued from below the bar": "Rescued answers",
"You send an answer before every place is checked": "Answer before all places checked", "Crop rows and streets repeat": "Repeating rows: one-row slip",
"What do your wrong answers look like": "What wrong answers look like", "At which heights do you stay silent": "Silence by height",
"“True place removed”: how is that test built": "“True place removed” test",
"How do we turn a match into the final latitude": "Match to latitude and longitude", "Which correction parts earn their place": "Which correction parts matter",
"PnP gives a camera position too": "PnP camera position", "What if the ground is hilly": "Hills and height zero level",
"How much rests on the drone's tilt": "Tilt, height, lens readings", "How far do you trust the match's tilt": "Trusting the match's tilt",
"Which version of the match's tilt": "Tilt version kept", "Why does d2 score lower than d1": "Why d2 scores lower than d1",
"The test map is Cartosat-3": "Cartosat-3 test map", "Why one brightness stretch": "One brightness stretch",
"A photo between two zoom levels": "Between two zoom levels", "Your board ran an 890 km² map": "10,000 km² in memory",
"If the map itself is a few metres off": "Map a few metres off", "Heat looks different at night": "Day and night",
"The HyTES photos are rendered": "Rendered HyTES as evidence", "What if the map is years older": "Map years older than flight",
"Why not turn the map into a thermal picture": "Map to thermal first?", "How do you know your own data is right": "Checking our own data",
"The compression is fitted on the test map": "Compression fitted on test map", "What if the map has blank areas": "Blank areas, two UTM zones",
"Preprocessing a big map takes hours": "Preprocessing time", "68 GB of BoQ + MegaLoc fingerprints": "68 GB of fingerprints: worth it?",
"Could the map be compressed further": "More compression?",
"From 0.884 to 0.967": "0.884 → 0.967: speed or algorithm?", "Which speed-ups did we keep or drop": "Speed-ups kept or dropped",
"Do the speed-ups change the answers": "Speed-ups vs answers", "Does the fused transformer change the answers": "Fused transformer vs answers",
"Are your GPU kernels correct": "Kernels: correct? compile fails?", "How are the GPU kernels built and run": "How the kernels run",
"Best-cell search: how does the kernel": "Best-cell kernel", "Fused LoFTR layer": "Fused LoFTR layer",
"Map transformed once": "Map transform shared", "Where does one matching window spend its time": "One window's time on the Jetson",
"Can the same photo get a different answer": "Same answer on a rerun?", "Why not simply use TensorRT": "Why not TensorRT",
"How long does a photo take on the Jetson": "Time per photo", "Does the time hold for every photo": "Slowest photos",
"What if a photo hangs": "Hangs and crashes", "Does the 28.5 s stop throw away": "The 28.5 s stop",
"The small Jetson scores higher than the A100": "Jetson beats the A100?", "Does the Jetson slow down or overheat": "Heat over long runs",
"Same code on a different machine": "Different machine, same answers?", "How do the GPU and CPU share the work": "GPU and CPU split",
"Fine matching starts before the vote is done": "Early fine start: wasted work?", "Photos come from one flight": "Why not the previous position",
"Does fine-tuning on the map slow the Jetson": "Map fine-tune: Jetson time, real photos?", "How does BoQ fine-tuning work without rebuilding": "BoQ fine-tune, same map bank",
"What if the test drone uses a different camera": "Different camera or lens", "How is the container built": "Container and storage",
"What would we improve next": "What we would improve next",
"PnP math in detail": "PnP math in detail", "How we blend metadata tilt and PnP tilt": "Tilt blend on SO(3)",
}
P = os.path.join(sys.argv[1], "index.html")
s = open(P, encoding="utf-8").read()
miss, n = [], 0
def row(m):
    global n
    full = m.group(2)
    hit = [v for k, v in L.items() if full.startswith(k)]
    if len(hit) != 1: miss.append(full); return m.group(0)
    n += 1
    return m.group(1) + f'<span title="{full}">{hit[0]}</span></a>'
s = re.sub(r'(<a href="#\d+"[^>]*><b [^>]*>\d+</b>)<span>(.*?)</span></a>', row, s)
# shorter rows: bigger text in the two-column lists
s = re.sub(r'(<a href="#\d+" onclick="event.stopPropagation\(\)" style="[^"]*?)font-size:23px(;line-height:1.25;border-top)', r'\1font-size:28px\2', s)
open(P, "w", encoding="utf-8").write(s)
print(P, "rows shortened:", n, "| no label:", miss)
