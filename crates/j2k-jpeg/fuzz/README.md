# j2k-jpeg fuzz targets

`cargo xtask fuzz-run` runs these with the other workspace fuzz targets.

The seeds are copies of files in `corpus/conformance/`, except
`restart_short_interval_16x8.jpg`. That one is written by hand: its first
restart interval ends too early.
