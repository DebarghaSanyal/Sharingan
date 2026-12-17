CROW VANISH — GIF + SOUND EDITION

Contents
- crow_vanish.py
- crow_assets/crow_flight.gif (animated transparent crow frames; all birds use this GIF)
- sounds/crow_flock_vanish.mp3 (layered flock-style vanish cue)
- sounds/crow_return.mp3 (distinct return cue)

Install
  pip install opencv-python numpy "mediapipe==0.10.21" pyvirtualcam pillow pygame

Run
  python crow_vanish_itachi.py

Hotkeys in preview window
  SPACE = vanish / reappear
  B     = recapture empty background
  Q     = quit

Audio
The two included WAV cues are original synthesized sound-design effects, not field recordings.
Use --mute to disable audio. If pygame/audio initialization fails, video continues silently.

GIF note
All rendered crows now use the looping animated GIF, with independent playback phase and speed.
GIF supports only binary transparency; the script softens the decoded alpha edge slightly.
