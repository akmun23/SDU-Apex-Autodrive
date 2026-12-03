# Optional first-install acceleration

In an **exclusively owned**, fresh `0700` checkout without a `build_task`
directory, add `--private-native-prebuild` to the ordinary
`track_optimizer.py <map.yaml>` command. It changes no solver setting,
vehicle model, source validator, map, or seed. Do not remove an existing
build directory to use this: prior builds are cheaper and are left unchanged.

The only qualified configuration so far is Linux x86_64 with Debian GCC
14.2.0-19, exact listed repository/loader inputs, and a trusted local
compiler, linker, system headers, kernel and owner-controlled directory.
Other sources, hosts and general Ubuntu installations just use the existing
build path. No downloads, network, cross-user cache or previously optimized
raceline are used. The output says `installed` only after **both** complete
shared libraries match independently retained legacy SHA-256 values.
`stock` does not attest existing caches; it merely defers to the ordinary
builder. A concurrent installer at publication is a hard error.

Why it can save startup time: both stock ABIs compile the same large vehicle
model and wrapper. Snapshotting the five qualified C++ inputs and compiling
the common objects once gives the exact same independent command and replay
ELFs. Source/header/object bytes for the compiler/linker are sealed Linux
memfds; the two completed files are published as a whole with a no-replace
directory rename. A mismatch never publishes partially verified binaries.
This is a one-off installation cost, not a faster IPOPT iteration or lap.

## Measured boundaries (Practice, 2026-12-03)

On the qualified builder, starting two fresh CLI processes sequentially with
only the Practice YAML and PGM and no previous native build, archive or seed:

| Path | Wall to first geometric shooting initializer | Aggregate CPU |
|---|---:|---:|
| Ordinary separate native builds | 46.549 s | 46.467 s |
| Qualified one-shot, new build root | 25.411 s | 25.357 s |

One paired sample. Both output libraries matched in full, all four geometry
CSVs matched and both runs produced the same 1,034-hold initializer
(`b4a0877aab590628b0fb39dbdae254af176946e04f9fd2813729719de65ce768`).
The timed region begins after Python imported command_ocp and ends just before
the **first vehicle solver invocation**. It is not time to a certified lap.

The portable geometry path runs on other compilers as well. For 259 Practice
stations and 201 candidate lateral offsets, exact connected-corridor bounds
needed 604,516 instead of 2,290,596 map-distance probes: 34.69 vs 133.13 ms
(median of five alternating calls per implementation). Bounds matched at
every station; no monotonic-free-space assumption is used. On three fresh
map-to-first-initializer starts per implementation **with the same native
binaries already installed**, median measured wall time was 3.306 vs 3.433 s.
One pair reversed, so treat the small whole-startup difference as noisy.
All geometry files and the first initializer matched in all six runs.
Neither timing demonstrates faster IPOPT convergence or a new lap time.
