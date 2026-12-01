# Experimental fork vs. Foxhound 0.8.2.0

Benchmarked on December 1, 2026, on a GeForce RTX 4070 12 GB under Windows 10. Both runs used the Series X profile and 2560×1440 SDR output.

**Result:** Typical frame timing was effectively tied. The experimental run had fewer frames above 100 ms and a 28% shorter worst hitch. The regular launcher had slightly fewer frames above 50 ms. These are observations from two gameplay logs with different render settings and cache states.

| Measurement | Experimental fork | Regular Foxhound |
| --- | ---: | ---: |
| Backend or launcher | Rust (FRAN), comparison and preload off | Launcher 0.8.2.0, experimental BC7 switch absent |
| Internal resolution | 2560×1440 | 1484×835, DLSS Balanced |
| Frame generation | Off | Off |
| Reporting windows | 78 | 85 |
| Logged frames | 1,781 | 1,722 |
| Median of reporting-window medians | 33.8 ms | 34.0 ms |
| Frames over 50 ms | 408 (22.9%) | 364 (21.1%) |
| Frames over 100 ms | 40 (2.2%) | 87 (5.1%) |
| Worst individual frame interval | 2,846.3 ms | 3,954.9 ms |

The experimental run used a warmed pipeline library. Gameplay sequence, cache warmth, and internal resolution were not matched. The experimental run used the original Rust decoder with hybrid preload disabled, so these logs do not measure a native BC7 or preload speedup.

## Troubleshooting notes

- **Picture and textures.** The picture stayed visible with FRAN, though the player reported texture defects. A separate comparison run found zero mismatches and zero native rejections across 1,024 sampled live BC7 requests. The earlier black screen remains unexplained.
- **Long hitches.** Multi-second present intervals appear in both logs. In an earlier experimental run, Foxhound reported its GPU queue empty for 4.80 seconds during a 5.16-second interval. CPU resource refresh and copy preparation were substantial in that window. This supports investigating submission starvation for that hitch.
- **Sustained slow sections.** The regular launcher also reported multiple late windows at roughly 47–61 ms median frame time while Foxhound estimated the GPU was 90–98% busy. This is a separate pattern from the earlier queue-idle hitch.

## Chart data

```csv
run,windows,frames,median_of_window_medians_ms,over_50_count,over_50_pct,over_100_count,over_100_pct,worst_frame_ms
experimental_fran,78,1781,33.8,408,22.9,40,2.2,2846.3
foxhound_0_8_2_0,85,1722,34.0,364,21.1,87,5.1,3954.9
```

The median above is the median of the periodic log windows, rather than a pooled per-frame median or average FPS. Percentages use all frames counted in each log and are rounded to one decimal place. Keep the hitch duration on a separate chart scale from typical frame times.

For a controlled follow-up, keep the same save, route, camera, cache state, output and internal resolution, and DLSS mode. Change only the setting under test.

## Source logs

- Experimental FRAN run. Foxhound log ID `foxhound-20261201-182343.log`.
- Regular launcher run. User-supplied Foxhound 0.8.2.0 log beginning at 17:38:44 UTC on December 1, 2026.
- BC7 comparison. Foxhound log ID `foxhound-20261201-181854.log`.
