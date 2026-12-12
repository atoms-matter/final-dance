# Answer correction: the full math from a match to the final latitude and longitude, one slide.
# Source: handoffs/pipeline-analysis/codebase-explained/03-fine-match.md sections 4.15-4.18 (ir_engine.py:501-621, oblique.py:48-74, geo.py:16-31).

def pm1():
    b = [x_h("How do we turn a match into the final latitude and longitude?")]
    b.append(x_sub("Six steps, run once per answered photo. The match fixes where the camera looked; the tilt and the height take us back to the drone."))
    M = "font-family:Georgia,serif;font-style:italic;color:var(--lime)"
    rows = [
        ("1", "Where the camera looked",
         "the photo centre through the matched homography H lands on the map",
         f"<span style='{M}'>p = H [c<sub>x</sub>, c<sub>y</sub>, 1]<sup>T</sup> → G = map(p<sub>1</sub>/p<sub>3</sub>, p<sub>2</sub>/p<sub>3</sub>)</span>"),
        ("2", "Height above the ground",
         "terrain from the DEM under that spot",
         f"<span style='{M}'>h = alt + alt<sub>take-off</sub> − DEM(G)</span>"),
        ("3", "Camera tilt from the match (PnP)",
         "matched map points lifted onto the terrain, X<sub>i</sub>; start from the IMU rotation",
         f"<span style='{M}'>R<sub>PnP</sub> = argmin<sub>R,t</sub> Σ<sub>i</sub> ‖ x<sub>i</sub> − π(K (R X<sub>i</sub> + t)) ‖²</span>"),
        ("4", "How loose that tilt is",
         "from the solve's Jacobian J and its residuals r, N points",
         f"<span style='{M}'>C = s² (J<sup>T</sup>J)<sup>−1</sup>, s² = Σr² / (2N − 6), u² = ½ (C<sub>xx</sub> + C<sub>yy</sub>)</span>"),
        ("5", "Blend with the IMU tilt",
         "d: how far PnP's tilt is from the IMU's; ignored if more than 3°",
         f"<span style='{M}'>w = 1 / (1 + 17.49 u²), R<sub>f</sub> = R<sub>IMU</sub> · Rot(w d<sub>1</sub>, w d<sub>2</sub>, 0)</span>"),
        ("6", "Step back to the drone",
         "along the blended camera axis r = R<sub>f</sub> [0, 0, 1]<sup>T</sup> (north, east, down)",
         f"<span style='{M}'>drone = G − h (r<sub>N</sub>, r<sub>E</sub>) / r<sub>D</sub> → lat, lon</span>"),
    ]
    for i, (n, head, sub, eq) in enumerate(rows):
        y = 290 + i * 112
        b.append(f'<div style="position:absolute;left:110px;top:{y - 14}px;width:1700px;height:1px;background:var(--line)"></div>')
        b.append(e_txt(110, y, 60, f"<b style='color:var(--lime);font-size:34px'>{n}</b>", 30))
        b.append(e_txt(175, y, 600, f"<b>{head}</b><br><span style='color:var(--grey);font-size:20px'>{sub}</span>", 25))
        b.append(e_txt(820, y + 6, 1000, eq, 28))
    b.append(e_txt(110, 968, 1700, "G: ground point · K: lens matrix · π: projection to pixels · x<sub>i</sub>: photo points · d = first two parts of the rotation vector of R<sub>IMU</sub><sup>T</sup> R<sub>PnP</sub>, in degrees · u in degrees", 19, "var(--grey)"))
    return x_foot_notes(b, "Submitted code: ir_engine.py (PnP, uncertainty, blend), oblique.py (step back), geo.py (pixels and metres to latitude and longitude).",
        "This is every step from an accepted match to the answer. One: the photo's centre goes through the homography the match found, which gives the map point the camera looked at, G. "
        "Two: height above the ground is the logged altitude plus the take-off elevation minus the terrain height at G, from the GLO-30 DEM. "
        "Three: PnP. Each matched map point is lifted onto the terrain to make a 3D point, and we solve for the camera rotation and position that best reproject those points onto the photo points, "
        "starting from the IMU rotation. OpenCV's iterative solver does this; if a flat-ground solve fits better, the flat solve is used instead. We keep only the rotation. "
        "Four: how loose that tilt is, from the solve's own Jacobian and residuals, the standard least-squares covariance; u squared is the mean variance of the two tilt angles. "
        "Five: the blend. d is how far PnP's tilt is from the IMU's. The weight w is one over one plus 17.49 u squared, so a tight fit gets most of the trust. "
        "We rotate the IMU attitude by w times d. If d is more than 3 degrees we ignore the match's tilt. "
        "Six: the camera axis of that blended rotation, followed down to the ground at height h, gives the offset between the drone and G. "
        "Subtracting it gives the drone's position, converted to latitude and longitude with the local metres per degree. "
        "IF PUSHED (do not volunteer): with fewer than 30 matched points there is no PnP and the IMU tilt is used alone; if PnP gives no uncertainty, w is 0.25. "
        "Before PnP the matched points are refined to sub-pixel and the sharpest 60 percent kept. A heading correction beyond 7 degrees, or the height fallback, "
        "uses the IMU tilt alone. Slide @@How far do you trust the match's tilt@@ shows the blend's effect; slide @@PnP gives a camera position too@@ why we do not use PnP's position.")


FINE_POS.insert(0, pm1())
