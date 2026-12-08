# Notes for agents

English subtitles for a German-speaking streamer's recorded stream, made with models that run on this machine.

Read `README.md` first.
It says how to run the tool, how the pipeline works and why, and where it falls short.
This file holds what the README and the code do not: where the work stands, what I decided, what was tried and dropped, and what to do next.

## State on 2026-12-08

This section goes stale first.
Update it when the state changes.

- The tool works end to end and has subtitled one recording, the sample stream: 6 hours 13 minutes, 1046 subtitles.
- Every threshold was set on that one stream: one streamer, one game.
- `just check` passes with 74 tests, and the end-to-end test passes on `talk.wav`.
- Nobody has watched the result in a player yet.
  It was checked by reading the subtitles against the German, and by rendering single frames with the subtitles on them.

## What I decided

- Recorded streams first.
  Live captions maybe later, and that is its own design: a streaming recognizer and a latency budget of a few seconds.
- The output is a subtitle file, played next to the video in VLC.
  Nothing is burned into the picture.
- I prefer local models over hosted APIs.
- There is one mixed audio track.
  I know of no separate microphone track.

## The sample stream

This repository is public, so the sample's URL is not written here.
Its video id is the name of the one directory under `output/`.

- YouTube labels the audio English, so YouTube's own captions hold the game's dialogue and almost none of the German.
- The audio is effectively mono: microphone, game voices and music in one mix.
  No stereo trick separates them.
- The game's voices are English.
  Its menus and its own subtitles are German, at bottom centre.
- Facecam and chat overlay are burned into the picture and move between scenes.
- 48 minutes are digital silence, in muted blocks of mostly 2 minutes.
- The streamer speaks for 46 minutes in total: short reactions and replies to chat, with long gaps, and English words mixed in.

## Files that are not in git

Recordings are third-party content, so `output/` and `samples/` are ignored.
They exist only on the laptop this was built on.

| Path | What it is |
| --- | --- |
| `output/<video id>/` | The finished run of the sample: the 1080p video (10 GB), the subtitles, the three stage files and the logs of the run. `audio.webm` is left over from before the video was downloaded. |
| `samples/<video id>/clips/talk.wav` | 0:07:00 to 0:11:00 of the sample. The streamer talks over a cutscene. This is the end-to-end test's clip. |
| `samples/<video id>/clips/mission.wav` | 3:00:00 to 3:05:00. Mostly game dialogue, with a few lines from the streamer. |
| `samples/<video id>/clips/twenty_minutes.webm` | 0:06:00 to 0:26:00. Long enough to compare the subtitles of two versions of the code. |
| `samples/<video id>/audio.en-orig.json3`, `frames/` | YouTube's own captions, and eight stills from across the stream. |

## Working here

- **The unit tests fake every model.**
  After a change to `speech.py`, `voice.py`, `transcription.py` or `translation.py`, also run `just test-end-to-end samples/<video id>/clips/talk.wav`.
  It takes 3 minutes and 4 GB of memory.
- **A saved stage hides a code change.**
  A run reuses `speech_regions.json` and `german_words.json` when they exist, so delete the changed stage's file and the one after it.
  `translations.json` is a cache keyed by the German sentence, so delete it only when the translator changes.
  Grouping words into utterances and laying out the subtitles run every time.
- **Judge a change by its subtitles.**
  Run `twenty_minutes.webm` before and after the change with `--subtitle-format srt` and a temporary `--output-directory`.
  Diff the two subtitle files, and read the differences against the German in `german_words.json`.
- **A full run is long.**
  The sample takes 90 minutes and 8 GB of memory, so start it in the background with stderr sent to a log.
  A progress line comes every 30 seconds.
- **The laptop has no ffmpeg, ffprobe or VLC.**
  The tool brings its own ffmpeg through `imageio-ffmpeg`.
  To render a frame with the subtitles on it, use the `static-ffmpeg` package in a throwaway virtual environment, because its build includes libass.

## Baseline: the full run of the sample

Compare a new full run against this one.

| Stage | Time | Result |
| --- | --- | --- |
| Detecting languages | 39m32s | 3555 regions: 935 German (40.5 minutes), 2620 English-sounding. |
| Comparing voices | 3m31s | 192 of the English-sounding regions kept (6.0 minutes), 2428 dropped (78.7 minutes). |
| Transcribing | 36m34s | 7452 words. |
| Translating | 9m22s | 1315 sentences, 1046 subtitles. |

147 of the 1046 subtitles exist only because of the voice match.

## Tried and dropped

Each of these was measured on the sample.
Reopen one only with a new reason.

- **Telling streamer from game by the transcript.**
  Whisper told to write German writes the game's English lines in German too, and after that the text no longer says who spoke.
  Letting Whisper pick the language for each 30 second window was slower (183 s against 156 s for 5 minutes of audio), and streamer and game alternate within seconds.
- **Language detection without the voice match.**
  It lost about a quarter of the streamer's sentences on the 20 minute clip, the ones with English words in them.
- **A better voice profile.**
  The profile is the mean voice of the German regions, weighted by their length.
  Building it from the best-matching half of those regions, from regions of 2 seconds or more, or with a second pass over every region scoring 0.5 or more, separated streamer from game no better.
- **faster-whisper's own silence removal** (`vad_filter=True`).
  It maps each word back into the recording by the word's middle.
  The first word after a removed silence starts slightly before the join, so it landed at the end of the previous sentence.
  `place_in_recording` maps a word by where it ends instead: on 42 joins no word's end crossed one.
- **Translating several sentences in one call.**
  Opus-MT returns one sentence for three: "Oh! Sie haben dich! Lucia ist im Gefängnis, was?" came back as "Lucia's in jail, huh?".
- **Other translators.**
  Timed on 18 of the streamer's sentences, on the laptop's CPU.

  | Translator | Seconds per sentence | Verdict |
  | --- | --- | --- |
  | Opus-MT, the one in use | 0.4 | Slang goes wrong: "I'm uncomfortable with lowkey for you". |
  | NLLB-200 distilled 1.3B | 2.6 | A little better. Its licence is non-commercial. |
  | NLLB-200 3.3B | 4.1 | Better again: "I'm lowkey uncomfortable for you". Its licence is non-commercial. |
  | MADLAD-400 3B | stopped after 8 sentences | Literal: "the car's a little bit on the ass". |
  | TranslateGemma 4B in llama.cpp | 9.0 | Fluent, but it makes things up: "Damit haben wir gerade unsere Seele verkauft" became "That's essentially what we've just done". The sample's 1315 sentences would take over 3 hours. |
  | TranslateGemma 12B in llama.cpp | 27 | The best: "Are some people already losing it today?". The sample would take 10 hours. |
  | Whisper `large-v3` in translate mode | not timed per sentence | No better than Opus-MT, much slower, and it leaves no German text to check or correct. |

- **One model with many threads.**
  Language detection in clips per second, as workers x threads each: 1x1 0.46, 2x1 0.69, 4x1 1.21, 8x1 1.65, 14x1 1.73, 1x4 0.61, 1x14 1.01, 4x3 1.71, 7x2 1.57.
  All 14 threads together give about 3.8 times one thread on this laptop, so single-thread workers side by side are already near the ceiling.
- **`BatchedInferencePipeline`.**
  In an early test it transcribed 5 minutes of audio in 117 s, against 156 s unbatched.
  It was never compared with the side-by-side workers the tool uses, so this one is open, not settled.

## What to do next, best first

1. **A shorter window for language detection.**
   This stage is the slowest: 40 of the 90 minutes.
   Whisper pads every clip to 30 seconds before encoding it, and a region is at most 6 seconds long.
   Encoding 10 seconds instead ran 8 times faster and changed the verdict on 3 of 276 regions, all short German ones that turned English.
   With 7 seconds, 10 of 276 changed.
   Untested: whether the voice match keeps those 3 regions anyway, and falling back to the full window when the two probabilities are close.

   ```python
   from faster_whisper.audio import pad_or_trim

   features = model.feature_extractor(clip)
   encoded = model.encode(pad_or_trim(features, 1000))  # 1000 frames are 10 seconds
   probabilities = dict(model.model.detect_language(encoded)[0])  # keys look like "<|de|>"
   ```

2. **Punctuation and names.**
   Whisper wrote 3% of the words without punctuation, spread over 11 separate minutes, and those sentences translate worst.
   It also mishears names and slang: "lowkey" became "Loki", "TOS" became "toss".
   Each piece is transcribed without the text before it (`condition_on_previous_text=False`), so I think nothing sets its style.
   Untested: a punctuated German sentence as `initial_prompt`, and the game's names as `hotwords`.
   Both are parameters of `WhisperModel.transcribe`.
3. **A second stream.**
   The voice threshold of 0.4 has a thin margin.
   On the sample one game line ("Yes, sir, I'm coming.") scored 0.40 and is subtitled, and the streamer's lines with loud game audio underneath score 0.39 to 0.55.
   151 of the 2620 English-sounding regions scored within 0.05 of the threshold.
   Run another streamer and another game before trusting it.
4. **Resuming inside a stage.**
   Language detection and transcription save only when they finish, so a crash 39 minutes in loses all of it.
   Translation already saves as it goes.
5. **Memory.**
   The whole audio track is decoded into memory, 8 GB for the sample.
6. **Live captions.**
   Out of scope until I ask for them.

## Leftovers on the laptop

The dropped experiments left about 20 GB of models in `~/.cache/huggingface/hub`: TranslateGemma 4B and 12B, NLLB-200 1.3B and 3.3B, MADLAD-400, and Whisper `large-v3`, `small` and `tiny`.
The tool needs four models: Whisper `large-v3-turbo` and `base`, Opus-MT and WeSpeaker.
I have not decided whether to delete the rest.
Models in that cache from before 2026-12-07 belong to other tools, so leave them.
