# Noise Cleaner (web page)

Noisy voice in, clean voice out: upload a recording or use the microphone, see the spectrogram
before and after, play both, download the clean voice. All processing is in the browser
(`gtcrn.js`, the same GTCRN filter and weights as the phone app); no audio is uploaded.

    python3 scripts/fetch_noise_sample.py                    # optional: the windy sample
    cp ~/trustvoice-data/wind_sample/windy_voice.wav frontend/noise_cleaner/
    python3 -m http.server 8765 -d frontend/noise_cleaner    # then open http://localhost:8765
    node frontend/noise_cleaner/test.mjs                     # checks the filter against the official model

The sample is not in Git. It does not clean phone calls.
