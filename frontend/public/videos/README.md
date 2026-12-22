# Optional Looping Video Backgrounds

The EchoTrace web app ships with bespoke misty rainforest artwork, Ken Burns aerial motion, volumetric god rays, fog bands, and Canvas firefly particles active immediately with zero missing media.

To layer real seamless looping MP4 backgrounds over any section, place compressed H.264 MP4 files here with these names:

- `forest-hero.mp4` — Section 1 full-screen misty rainforest canopy aerial footage
- `acoustic-canopy.mp4` — Section 3.01 twilight rain & rainforest canopy foliage loop
- `camera-trap.mp4` — Section 3.02 nocturnal forest trail wildlife clip
- `ecological-mist.mp4` — Section 3.03 misty understory depth loop
- `portal-forest.mp4` — Section 5 glowing clearing approach loop

Each video slot automatically lazy-loads, uses the matching poster image from `/assets/`, pauses when scrolled out of view, and gracefully falls back to the animated rainforest layer if absent or unsupported.
