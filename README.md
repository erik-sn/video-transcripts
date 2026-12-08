# youtube-translate

English subtitles for a German-speaking streamer, made on this machine.

The stream has one audio track: the streamer talks German over a game that talks English.
The subtitles cover the German only.
The English game dialogue is left alone, because the viewer can already understand it.

It has subtitled one stream so far, 6 hours 13 minutes long.
The subtitles are good enough to follow the streamer, and [Limits](#limits) says where they go wrong.

## Setup

```sh
mise install   # just, uv and node, at the pinned versions
uv sync
```

Node is there for yt-dlp, which runs YouTube's player JavaScript to get the download links.
To watch the result you need a player that shows subtitle files, such as VLC.

## Use

```sh
uv run youtube-translate "https://www.youtube.com/watch?v=<video id>" --download-video
```

This writes `output/<video id>/<video id>.ass` next to the downloaded video and prints the VLC command to watch them together.
A local video or audio file works in place of the URL.
`uv run youtube-translate --help` lists the options.

The first run downloads the models, about 2 GB.
Nothing is sent anywhere after that: speech recognition and translation both run on the CPU.

It is slow, because there is no GPU.
See [Speed](#speed).

## How it works

1. **Download** the audio with yt-dlp.
2. **Find the streamer.**
   A voice activity detector cuts the audio into stretches of speech of at most six seconds.
   Each one is kept when it sounds German (a small Whisper model, `base`, decides), or when its voice matches the voice that speaks the German (WeSpeaker).
3. **Transcribe** what was kept with Whisper (`large-v3-turbo`), with a timestamp for every word.
   Everything else is silenced first.
4. **Group** the words into utterances: whole sentences, split at pauses.
   Filler sounds are dropped, and so is the subtitle credit Whisper makes up on noise ("Untertitelung des ZDF, 2020").
5. **Translate** each sentence to English with Opus-MT.
6. **Write** the subtitles: at most two lines of 42 characters, on screen long enough to read.

Step 2 exists because Whisper cannot be trusted with the mixed track.
Told to write German, it translates the game's English dialogue into German, and after that nothing in the text says it came from the game.
So who is speaking is decided from the sound, before anything is transcribed.

Language alone is not enough, because the streamer mixes English into the German.
"Damn, die Grafik ist crazy" sounds English to a language detector.
On the sample stream that lost a quarter of the streamer's sentences, which is why the voice is matched as well.
Nobody has to say which voice is the streamer's: it is the one that speaks the German.

Subtitles go to the top of the picture by default, because the game puts its own German subtitles at the bottom.

## Files

Each video gets a directory under `output/`:

| File | What it is |
| --- | --- |
| `audio.*` or `<video id>.mkv` | The download: audio only, or the whole video with `--download-video`. |
| `speech_regions.json` | Every stretch of speech, its language, and how much its voice resembles the streamer's. |
| `german_words.json` | Every word the streamer said, with its start and end time. |
| `translations.json` | Each German sentence and its English translation. |
| `<video id>.ass` | The subtitles. |

A run reuses the files that are already there, so an interrupted run only repeats the stage it was in.
Delete a file to redo its stage.

To fix a bad translation, edit the English in `translations.json` and run again.
That takes seconds, because nothing is transcribed or translated twice.

## Speed

On the laptop this was built on (Core Ultra 7 265U, no GPU), the sample stream of 6 hours 13 minutes took about an hour and a half:

| Stage | Time |
| --- | --- |
| Detecting languages | 40 minutes |
| Comparing voices | 4 minutes |
| Transcribing | 37 minutes |
| Translating | 9 minutes |

The streamer speaks for 46 of those 373 minutes, and only that is transcribed.

Every model runs as single-thread workers side by side, because that gets more out of the CPU than one model with many threads: 1.7 clips a second against 1.0 in language detection.
`--cpu-threads` sets how many workers there are.
The default uses every thread the machine has, although past eight workers this laptop gains little.

## Limits

- Names get misheard.
  Whisper does not know the game's places and characters, and a wrong name is translated as if it were right.
- Twitch and gaming slang is translated literally or left as it is.
- Now and then Whisper writes a minute without punctuation, 3% of the words on the sample stream.
  Those sentences are split at pauses only and translate worse.
- When the streamer and the game talk at the same time, the louder one decides whether that stretch is kept.
- A game character who sounds like the streamer gets subtitles too.
  The voice threshold was set on one stream.
- An English phrase from the streamer is subtitled as it was said, or garbled, because the translator expects German.
- German from anyone else, such as a text-to-speech donation message, is subtitled too.
- The whole audio track is held in memory.
  The six hour sample stream needed 8 GB.

## Development

```sh
just check     # format, lint, types, tests
```

`just test-end-to-end path/to/recording` runs the real models on a real recording.
Recordings are third-party content, so none is in the repository.

`AGENTS.md` has the state of the work, what was tried and dropped, and what to do next.
