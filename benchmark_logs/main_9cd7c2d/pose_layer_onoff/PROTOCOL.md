# Pose-layer one-switch-off test (6 Dec 2026, written before any run)
Engine: main 9cd7c2d (main_9cd7c2d_full19/engine), its the_chosen_one_final case configs; production run serve; same priors / keys as main_9cd7c2d_full19.
Arms (one change each vs full): nodem = store copy without dem/ (DEM OFF: heights above take-off, planar tilt solve);
imu = image_tilt_max_deg -1 (no image-tilt blend, IMU tilt only); band4 = pre-9bed742 four dev2 altitude-band weight.
Sets: 15 HyTES cases (1,018 frames, DEM stores), P4 300 (no DEM store: nodem not run), Thermal-UAV test every 4th (588, no DEM store). d1 / dev2 excluded (report-only).
Report: per set, full minus arm (paired), site / 1 km-block bootstrap CI, gross counts, answered. No setting is chosen from this run; it only measures.
