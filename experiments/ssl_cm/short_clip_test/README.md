# Why short clips are called fake (22 December 2026)

Exploratory, small samples (30 to 40 clips per row); done after the v3 decision and changes nothing in it.
Same clips, different handling: `tile` (repeat to 4 s, what we do now), `native` (own length), `pad` (silence to 4 s).
Clean = real Hi-Fi TTS, itw = In-the-Wild. Thresholds are the January ones. Training clips were all at least 1.5 s.

```
v1 clean_short    tile             n=40 median   7.29  called fake@7.75 35%
v1 clean_short    native           n=40 median   5.67  called fake@7.75 18%
v1 clean_short    pad              n=40 median   5.01  called fake@7.75 2%
v1 clean_short    tile+noise-55dB  n=40 median   6.19  called fake@7.75 25%
v1 clean_long     4s_centre        n=30 median  -0.93  called fake@7.75 0%
v1 clean_long     cut1.2s_tile     n=30 median   6.92  called fake@7.75 40%
v1 clean_long     cut1.2s_native   n=30 median   4.63  called fake@7.75 7%
v1 itw_fake_short tile             n=40 median  10.78  called fake@7.75 90%
v1 itw_fake_short native           n=40 median   9.85  called fake@7.75 85%
v1 itw_fake_short pad              n=40 median   8.43  called fake@7.75 82%
v1 itw_real_short tile             n=40 median   3.52  called fake@7.75 0%
v1 itw_real_short native           n=40 median   2.25  called fake@7.75 0%
v1 itw_real_short pad              n=40 median   4.44  called fake@7.75 0%
v3 clean_short    tile             n=40 median   5.05  called fake@2.0 85%
v3 clean_short    native           n=40 median   3.43  called fake@2.0 82%
v3 clean_short    pad              n=40 median   4.02  called fake@2.0 90%
v3 clean_short    tile+noise-55dB  n=40 median   4.67  called fake@2.0 85%
v3 clean_long     4s_centre        n=30 median  -1.56  called fake@2.0 20%
v3 clean_long     cut1.2s_tile     n=30 median   5.38  called fake@2.0 90%
v3 clean_long     cut1.2s_native   n=30 median   3.13  called fake@2.0 60%
v3 itw_fake_short tile             n=40 median   4.84  called fake@2.0 92%
v3 itw_fake_short native           n=40 median   4.34  called fake@2.0 85%
v3 itw_fake_short pad              n=40 median   5.02  called fake@2.0 100%
v3 itw_real_short tile             n=40 median  -3.36  called fake@2.0 10%
v3 itw_real_short native           n=40 median  -4.14  called fake@2.0 8%
v3 itw_real_short pad              n=40 median  -0.23  called fake@2.0 28%
```

Reading: cutting the same recordings from 4 s to 1.2 s raises false alarms from 0 to 40 % (v1) and 20 to 90 % (v3) when tiled; at
native length to 7 % and 60 %. Shortness and tiling both contribute. No inference-only change is adopted: it needs a pre-set rule and more clips.
