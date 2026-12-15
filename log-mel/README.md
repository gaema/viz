# log-mel — what a speech model hears

> **▶ [Open this demo](index.html)** · [all demos →](../index.html)

Most speech recognisers read a log-mel spectrogram, not the waveform (self-supervised encoders such as wav2vec 2.0 and neural audio codecs are the exceptions that read samples directly). The signal is cut into overlapping windows; each window is tapered (Hann) and turned into a power spectrum; the spectrum is pooled through triangular filters whose centres are evenly spaced on the mel scale, `mel = 2595 · log10(1 + f/700)`, so they are narrow at low frequencies and wide at high ones; and the result is put on a log scale, floored so silence stays finite.

Two settings carry the trade. The window length `N` fixes the frequency resolution, `rate / N` Hz per bin: a long window separates close pitches but smears a click across many frames, a short one catches the click and blurs the tone. The hop sets the frame rate the model reads. Whisper, for example, uses a 25 ms window and a 10 ms hop at 16 kHz with 80 mel filters (128 in large-v3), so one second becomes 100 frames: it pads half a window at each end, which gives 1 + 16000/160 = 101 centred frames, and drops the last. This page does not pad, so the same settings give 98 frames. Whisper's filters also differ in detail: they use the Slaney form of the mel scale (linear below 1 kHz) and are normalised by area, where this page uses the formula above and plain triangles. The idea is the same.

Below some window length the lowest filters become narrower than one spectrum bin. They can then fall between bins, catch nothing and leave a blank row; the readout counts them.

The test sound is a steady 440 Hz tone, a sweep from 300 Hz to 3 kHz and a 4 ms click at 2.5 kHz, sampled at 8 kHz. The top panel is the linear spectrum (time across, frequency up from 0 to 4 kHz), the middle panel the filters with frequency across from 0 to 4 kHz, and the bottom panel the log-mel output (time across, one row per filter, lowest at the bottom).

Public sources: Radford et al. 2022, "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper); Stevens, Volkmann and Newman 1937 (the mel scale).
