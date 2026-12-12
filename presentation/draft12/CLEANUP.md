# draft12 = draft10 (presentation-endterm bef3030), cleaned

Removed what no slide uses. Nothing on screen changed: rendered to PDF before and after,
dark and light theme, 137 pages compared pixel by pixel; the only differences are looping
animations (backups 9, 12, 18, 20) that also differ between two renders of the untouched deck.
No console errors.

- js/scenes.js, js/L_scenes.js: 31 animation functions no slide uses (darts, count, tokcol, over,
  train, straight, terrain, desc, vote, match, loftr, base, route, gates, veto, tri, fuse, walk x2,
  coarse, vers, cfog, vote2, win, patch, inl, proof, ckpt, scat, ladder, deadline), and the image
  loads only they used (syn, nasa, t0-3, warp, tm, tp, raw, zoom).
- CSS: 338 rules whose selector names a class or id that appears nowhere in the deck
  (deck.css 107, draft7.css 60, bk.css 2, and the same in the L_ copies).
- assets/: 35 files no code or style names (22.6 MB): d2_cfog_*, d2_disc, d2_match.*, d2_peaks.*,
  d2_warp, dem_map, hero, hy_barren/hills/shrub, hytes_0-3, nasa_strip, tuav_0-3, tuavg_0-3.
- Presenting safety: the E key toggles edit mode only when the address has ?edit, and edits kept
  in the browser (localStorage) are applied only with ?edit. Saved edits in js/edits.js still apply.

Folder 43 MB -> 21 MB. The build scripts in src/ still produce the uncleaned version if rerun.
