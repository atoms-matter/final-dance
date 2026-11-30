"""Rankers: each one proposes where on the map a photo was taken. One module per ranker.

What every ranker must return for a photo, so answers can be combined later:
  spots   list of (x, y) in the map's coordinates, best first (the UAV's position, not a tile id)
  z       one confidence number, higher = surer

A ranker may keep its own map index, built once per map. It takes map pixels from coarse.map_reader and photos from
coarse.photo. DINOv2-based rankers also share the network's first blocks through Dino.trunk, but no ranker calls another.
Code that combines rankers goes in coarse/fusion.py, not in here.
"""
