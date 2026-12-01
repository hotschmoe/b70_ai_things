# TensorFold Flash-Next update and serving comparison

## 2026-12-01 06:00 UTC - Campaign start

CONFIG -> User requested an eight-hour local TensorFold update and
optimization campaign ending with TensorFold on the hotschmoe-dd
service and endpoint. Use the frozen a4b1394c release as the fallback.
The starting daily is Strata Linux SYCL 0.1.69 EP. Retain the
ISTA GSQ-RCO IQ3_XXS weights, two B70s, same host and driver stack and
existing production MTP settings for the initial matched comparison.
Store raw logs and configs in
/mnt/vm_8tb/b70/results/tf-flashnext/campaign-20261201/.

COMMAND -> Freeze the TensorFold profile and binary hashes. Compare
the two engines in one leased window using the same HTTP client,
short C1-C4 coding, cold 4K and 32K C1, four cold 20K histories, and
multi-turn cache follow-ups. Use cpu-run --quiet and pair health
around each arm. Read the latest upstream stable and main before
selecting update candidates.

RESULT -> The upstream XPU path still uses sharded MLX safetensors,
and the fork carries the two-card GGUF loader, kernels and KV/vision
paths. The already completed suffix-book trial (r5-t1-window1) passed
identity but regressed fresh coding and prose. Leave it disabled.
The new isolated fork branch has a targeted upstream grammar OOM
ownership fix and an opt-in profiler accounting fix. The focused
grammar test catches a real baseline leak and passes with the fix.
Claude Fable and Opus CLI calls at high effort returned a subscription
error before a model responded. Source and history audits used
independent Terra 6.1 workers.

VERDICT -> Start with matched production profiles. Keep the frozen
artifact intact while qualifying small, separately measured changes.

## 2026-12-01 06:15 UTC - Matched baseline and frozen daily

CONFIG -> Strata release ffe61bdd and TensorFold a4b1394c, both
production Flash-Next ISTA IQ3_XXS profiles on the same pair. This
compares deployed recipes, including their existing draft and
cache settings.

COMMAND -> window.sh strata frozen, window-20261201T060133Z.
The request payloads and caps matched. Cold prefill is measured
to the first content event, including HTTP and admission.

RESULT -> Both arms passed four concurrent arithmetic checks and
all 12 long-prompt marker checks. Two repeats per short shape,
1500 tokens at C1 and 512 tokens/stream at C2-C4. Coding aggregate
decode was 133.7/139.2/153.8/158.3 tok/s for Strata and
152.4/185.4/187.0/243.6 for TensorFold. First token on the
cold 32K prompt took 27.37 vs 25.37 s. The actual appended
32K follow-up took 0.37 vs 1.36 s. In the TensorFold log,
the restore took 24.67 ms and one cache save took 1027.56 ms
enqueue-to-completion. The cause of the long save is unproven.
Both native exits were clean and both cards passed post-health.

VERDICT -> Start the frozen TensorFold build under the canonical
user unit at the end of the window. Authenticated model identity,
vision, tool round trip, four concurrent requests and 2048-token
streaming passed through port 18080. This is the live fallback
while the independent candidate worktrees are tested.

## 2026-12-01 06:40 UTC - First rebuilt candidate and prefill trace

CONFIG -> R1 1f88f63d, upstream grammar OOM ownership fix and
default-off two-rank prefill profiler. Reuse the frozen production
GGUF, slots, draft settings, int8 pages, RAM tier and client workload.
The R1 diagnostics arm alone enables prefill and cache timing.

COMMAND -> CAMPAIGN_DRIVER=compare-next.py window-v2.sh r1:full
diagnostics:diagnostic, window-20261201T062036Z in the campaign results.
R1 native SHA256 74fe622d0bf1f2be177717683f3921c2be2c1d90e6201ea418d394335c4b1a6d.

RESULT -> 32/32 outputs match the frozen run's text digests and
token counts. Coding throughput across C1-C4 is
153.0/185.4/198.7/238.2 tok/s, within run-to-run variation on these
two repeats. Both arms exited 0 and passed pair health.
At 36,329 profiled prefill rows, rank 0 measured 20.32 s of
kernel activity and 4.20 s of gaps. Rank 1 measured 19.42 s
and 5.02 s respectively. The rankings start with paged sparse
attention (3.77 s), dense prefill GEMM (1.67 s), then HC down
and up projections (1.38 and 1.37 s). Routed projections consume
substantial time across multiple quant-specific kernels. The
rank timelines overlap and the profile injects drains.
Six correct 32K appended follow-ups span 0.24 to 1.15 s TTFT.
One 314 MB/card save took 627 ms versus 78 ms after preparation.
The host tier pins RAM in 1 GiB increments, with one slab already
pinned per card at startup.

VERDICT -> R1 passes the first production-output comparison.
Profile enqueue, frame reservation and preparation separately
before attributing slow saves. Stage checkpoint spacing, startup
slab reservation, paired-head attention, strided projection
output, and C8 projection geometry behind separate controls.
Keep the frozen build as the canonical fallback between windows.

## 2026-12-01 06:48 UTC - Recorded decode trace and cache startup correction

CONFIG -> Same R1 serving recipe. Short 128-token greedy coding at
C1 and C4, with trace off, host phase markers, and recorded bucket-4
diagnostics. Cache-gap R2 158f8ef6 was queued after the trace arms.

COMMAND -> CAMPAIGN_DRIVER=compare-next.py window-v2.sh
r1:decode-profile markers:decode-profile bucket4:decode-profile
r2-off:diagnostic r2-gap64:diagnostic, window-20261201T063625Z.
Read decode-traces/markers-provisional.json and the closed
bucket4-device-summary.json. R2 host tests had checked spacing
behavior but missed its native environment registry entry.

RESULT -> The traced median rounds were 20.36 ms at C1 and
28.66 ms at C4. Verification measured 15.31/21.62 ms and
drafting 4.64/6.94 ms. At C1 the 21 four-row diagnostic windows
took a median 18.36 ms with 0.119 ms of queue-submit time.
Rank 0 attention/HC and MoE/HC spanned 6.87/8.29 ms. Inclusive
attention and MoE AR spans were 1.00 and 1.25 ms. Rank 0
kernel timestamp union was 13.42 ms. The diagnostic adds
barriers and does not capture C4's usual 8/16-row buckets.
The trace arms each passed pair post-health and exited 0.
R2 exited 134 during startup when the strict parser read its
unregistered gap key. Both cards passed recovery health and
the frozen daily listener passed health after restart.

VERDICT -> Fix the registry in the next candidate and test
the native setting defaults and valid/invalid values before
using the GPU window. R2 produced no latency comparison.
Focus decode work on the verified window and draft body.
Check bucket 8 and seeded sampling in a later window.

## 2026-12-01 07:05 UTC - Cache slab stalls isolated

CONFIG -> R3 8a89c1ac1 with original production model, eight
200K-capable streams, 512-row prompt chunks, paged INT8, RAM
parking/mirror, and unchanged recorded verify and draft policy.
Use the same cache/device timings in all three serving arms.
Change startup slabs per card from 1 to 3, or independently set
the optional checkpoint gap to 64 tokens.

COMMAND -> stage-r3.sh and window-v3.sh r3-micros
r3-cache1:diagnostic+token-oracle r3-cache3:diagnostic
r3-gap64:diagnostic. Raw evidence is in window-20261201T065404Z.
R3 native SHA256 70d0f0b01073bc4527c319aefaab55460bc730f43a0adacbc55c26697c28cb8b.

RESULT -> All nine prompt and follow-up outputs matched by text
digest and token count across the three arms. The six actual
32K appended turns reused the exact same cache positions.
Their TTFT median and max were 1.215/1.727 s with one warm slab,
0.754/1.578 s with three, and 0.666/1.375 s with gap 64.
Four baseline outliers spent 738-1276 ms in snapshot reservation
and each grew both host pools by a 1 GiB slab. Queue wait was
under 1.1 ms in those saves, preparation under 0.3 ms, and the
copy phase about 75-110 ms. The gap reduced saves above the chosen
32K cache position from 16 to 12. Three slabs still needed later
growth. Each server exited 0 and passed both-card post-health.
The frozen unit restarted after the window.

RESULT -> Card 0 passed 576 C8 projection comparisons on each
of raw and split weight layouts over all 48 layers. Both loaded
kernels report zero private and spill bytes. Card 1 passed all
24 fused activation preparation checks including both output
byte buffers, guard bytes, and input preservation. These are
isolated correctness checks. The first R3 serving token-stream
oracle returned complete 256-token greedy and seeded sampled
responses at C1 and C4 with drafts enabled and disabled.

VERDICT -> Test six startup slabs with and without gap 64 to
check whether moving allocations out of the request path removes
the tail. Check branch reuse and RAM park/restore before enabling
either control. Use matched serving or prompt A/B screens for
kernel speed. Do not infer throughput from fixture parity.

## 2026-12-01 07:21 UTC - Cache tail and C8 serving results

CONFIG -> R3 native 70d0f0b0. Keep the same model, slots, chunk,
recorded INT8 and MTP settings. Measure six warm slabs and then
six slabs plus optional gap 64. Separately compare the C8 fused
projection with its extra column groups at 5-8 rows, off vs on.

COMMAND -> window-v3.sh r3-cache6:diagnostic
r3-cache6-gap64:diagnostic r3:decode-screen+token-oracle
r3-c8h2:decode-screen+token-oracle, window-20261201T070611Z.
Each decode cell uses three repeats, 1024 C1 tokens or 640 per C4
stream. Sampled mode uses T=0.6, top-k=20, top-p=0.9, seeded
sampling and presence penalty 0.8. The token stream oracle also
checks complete 256-token ID arrays with drafts on and off.

RESULT -> With six warm slabs, the six appended 32K turns had
median/max TTFT 0.395/0.398 s. Adding gap 64 yielded
0.313/0.315 s versus the earlier 1.215/1.727 s one-slab control.
Cache positions and outputs matched. Warm-allocation cost at
startup was 3.53-8.32 s. The maximum measured reservation for
the later 32K saves was 0.119 ms. This pins RAM before it is
needed in a request.

RESULT -> C8 projection retained all 30 decode output hashes,
token counts and finish reasons and matched 20/20 complete
token-ID streams in the oracle. Greedy C1 was 148.0 -> 148.7
tok/s and greedy C4 aggregate 243.2 -> 250.7 tok/s. Sampled C1
was 140.7 -> 141.6 and C4 aggregate 214.1 -> 216.2 tok/s.
All four experiment arms exited 0 and passed both-card health.
Editing the runner during this window caused a trailing shell
error after the four arms finished. Its cleanup restored the
frozen unit, and the daily health check passed. The next runner
executes a separate script copy for each window.

VERDICT -> The six-slab setting removes the observed allocation
tail. Qualify the gap with branching, RAM pressure and long
contexts. C8 projection has a small positive first C4 comparison.
Repeat it in the consolidated candidate before promotion.

## 2026-12-01 07:40 UTC - Single-load prefill A/B and named decode

CONFIG -> R4 efa3f464 built with Zig 0.17 in 431 s, native
SHA256 a8edbaf043b19a322f8ef9e02edc5ee4ac1ab4d95a9908cb4893205ef07853d0.
Use the same flash model and paged INT8 recording. The standalone
prefill harness uses the same 512-row passes with a 1024 allocation
cap at a fixed 4103-token chat prefix and includes MTP absorption.
Reset and explicit synchronization occur outside timing.

COMMAND -> window-v4.sh r4-prefill-ab:7,4103,all,2
r4-bucket4:decode-profile r4-bucket8:sample-profile r4:token-oracle.
Evidence window-20261201T072732Z. Compress host trace analysis
with decode-traces/analyze_decode.py. Named kernel manifests match
every rank's diagnostic interval order and include actual grids.

RESULT -> Across the seven single-load A/B/A arms all checked
final logits, draft IDs/probabilities and eight forced-continuation
logit hashes match. Relative median elapsed time against the
bracketing controls: paired heads +3.18%, GDN J2 -1.21%, J4 +1.23%,
strided GEMM -0.67%, fused activation prep -0.49%, expert generation
2 -1.12%, MTP cache-only absorption -1.47%. Individual wins are
small. R3 vs R4 served token oracle matched 20/20 complete streams.
All GPU steps exited cleanly with healthy cards and the frozen
daily service restarted.

RESULT -> The named C1 R4 recorded capture ranks fused projections
1.65 ms, HC down 1.60 ms and HC upmix 1.55 ms by per-rank timestamp
union. The typical sampled C4 R8 capture saw 2.98, 1.78 and 1.86 ms
respectively. C4 R8 diagnostic replay median 24.73 ms over 26 windows.
C4 host-marker medians included 2.14 ms for sampling and 5.52 ms
in MTP, of which body append 3.71 ms, body drain 0.69 ms,
gather 0.62 ms and score 0.13 ms. These spans are diagnostic and
overlap with enclosing phases. The two ranks' durations do not sum
to end-to-end latency. Outputs are r4-bucket4-summary.json and
r4-bucket8-summary.json under decode-traces.

VERDICT -> Leave paired heads and GDN J4 off on this shape. Carry
GDN J2, expert generation 2 and cache-only MTP absorption into
longer shape and serving screens. Profile larger solo chunks with
separate quality gates. R5 stages bounded shared penalty gathers
and live-lane MTP head scoring against measured sampled-path costs.

## 2026-12-01 08:08 UTC - Larger prefill chunks and R5 decode screens

CONFIG -> R4 standalone cold prefill on the deployed model and paired
B70s, exact 4103-token fixture, common 1024-row allocation cap. R5
5f00f64e4 serves the same production recipe with the new controls off,
penalized sampling batch only, or active draft-head lanes only. R5
native SHA256 8dccb1ae94d88476e69c8129886c3f5fb8bbea613cf99b2d3cb417bdc3a96945.

COMMAND -> stage-r5.sh and window-v4.sh r5-merge-micro
r4-prefill-ab-chunk:7,4103,chunk1024,2 r5:decode-screen+token-oracle
r5-penalty:decode-screen+token-oracle r5-mtphead:decode-screen+token-oracle.
Raw identity, health, output IDs, logs and matched.json are in
window-20261201T075222Z. Short decode repeats each C1/C4 greedy and
seeded traffic three times. Sampled traffic uses temperature 0.6,
top-k 20, top-p 0.9 and presence penalty 0.8.

RESULT -> With 512-row chunks standalone median is 2.891 s versus
2.604 s for 1024 rows (1419 vs 1576 tok/s, -9.9% elapsed). All samples
matched full last logits, three draft IDs and probabilities, and
full logits at eight forced continuation rows. The page-merge/gate
fusion passed device output bits and canaries on card 0. Its full
path latency was not timed. R5's first compile found a missing type
on the default Sampling value. The explicit type fixed the build,
and the full environment suite and GPU screens ran on that binary.

RESULT -> With penalized batching off/on, C1 greedy was 149.1/147.9,
sampled C1 141.7/141.4, C4 greedy 245.7/244.3, and sampled C4
215.5/218.3 tok/s. With the draft-head lane change alone those were
149.7, 141.9, 246.3, and 215.6. Each candidate matched all 30
text/count pairs and all 20 complete raw token-ID streams including
target-only requests. A mandatory short-prefix save at token 100
took 1.69/1.29/1.35 s for the same C4 repeat across the three arms.
That repeat's max in-flight SSE gap was 1.82/1.41/1.47 s. The
phase timings were off. Earlier timed long-prefix arms established
pinned-slab reservation as a mechanism, with short cases pending
confirmation on the same workload. All three clean exits and pair
post-health checks passed.

VERDICT -> Carry the 1024-row solo chunk into longer exact and mixed
serving tests. Keep 512 rows while a peer decodes. Repeat sampled C4
with the warmed cache and the new top-k kernel. Short decode did not
show a material standalone gain from the draft-head lane change.

## 2026-12-01 08:41 UTC - Served prefill, two near-200K streams and RAM recovery

CONFIG -> R4 efa3f4649, matched warmed 6 GiB/card RAM cache with
64-token optional snapshot spacing, exact C8 H2 and measured
GDN2, routed-prefill generation 2 and cache-only MTP absorption.
Compare solo 512 vs 1024, busy 512 in each. Auto arena for normal
traffic. Reduced 100-page arena only in the separate pressure arm.
All use the same ISTA IQ3_XXS model, eight API lanes and 200K cap.

COMMAND -> window-v5.sh r4-proposed:decode-screen+prefill-screen+mixed+cache-branches+token-oracle
r4-proposed1024:prefill-screen+mixed+cache-branches+token-oracle+long-resident
r4-proposed1024-park:park-proof r6-micros.
Raw records in window-20261201T082028Z. Prefill counts exclude reused
prefix tokens. C4 prefill takes the last first-token arrival. The resident
test sends two 194861-token ledgers, then overlaps their cached coding
follow-ups. The pressure test compares each of eight 11K requests at C8
against its own complete 300-token solo output IDs.

RESULT -> 512/1024 solo cold 4K prefill 1482/1630 tok/s, 32K
1395/1519 tok/s, four cold 4K prompts 1462/1567 tok/s. All 14 prefill
outputs, branch/rewind markers and all 20 complete short token streams
matched. Both mixed decoder medians were near 383 ms with one 512-arm
1.719 s max gap aligned with a 1.704 s cache save under fuller load.
The 1024-arm mixed max gaps were 0.397 and 0.400 s. The warmed 512
recipe also removed the recurring short C4 repeat's cache-save stall:
last-arrival TTFT 2.458 to 0.782 s and largest emitted-token gap
1.817 to 0.183 s versus the earlier R5 short control. This short comparison
changes the cache settings and exact kernel recipe together. Short R4
greedy/sampled C4 medians reached 249.1/225.0 tok/s.

RESULT -> Auto KV found 1109 pages at 1024-row cap, enough for two
200K lanes. Both long markers were exact. The follow-ups used 194854
cached tokens each, reached 194998 input tokens, generated 512 tokens
on both lanes and overlapped 6.623 s at 128.9 aggregate tok/s. There
were no parks under auto KV. The reduced arena produced 89 parks and
85 restores with no errors and identical complete IDs for all 8
streams. All three serving arms exited zero and passed both-card health.

RESULT -> R6 3b1b81742 native SHA256
c0fd0d147ec138c576b88ee1266a299780f05bc312d36a0b9b9e77c87f25861c.
The same window ran model-free single-card probes in parallel. Four-key
paged attention PM/PL/PO matched every bit on both cards. The top-k
partition kernel passed raw bits for four shard widths, four K values,
NaNs/infinities/ties, and canaries. Representative four-row K=64
partition launch fell from 613.2 to 37.4 us on card 0. This timer excludes
merge and serving. Card 1's HC R8 matched four real-weight fixtures with
zero reported spill or private bytes. Measured N=324 was 15.469 to
15.313 us, close to the original. Pair health passed after the probes.

VERDICT -> Qualify the 1024 solo, 512 busy R4 recipe for the canonical
service smoke. Keep auto VRAM sizing and the frozen profile for rollback.
Measure top-k in requests before considering promotion. Treat the R8
HC difference as small until a recorded-window result shows otherwise.

## 2026-12-01 08:46 UTC - Qualified campaign build live

CONFIG -> Promote the R4 efa3f4649 1024-solo/512-busy recipe qualified
above. The canonical systemd unit uses tf-dd-campaign.env. The original
a4b1394c tf-dd-prod.env and unit drop-in are kept for immediate rollback.
Retain the frontdoor and hotschmoe-dd as the primary client model ID.

COMMAND -> deploy/early/cutover.sh after the pair windows and both-card
health. Verify the native hash and staged systemd configuration, wait for
an idle daily service, reload the unit and verify authenticated models,
auto KV budget and dd_functional.py through port 18080.

RESULT -> The service is active and healthy with eight streams. The
primary and research aliases match. Arithmetic at C4, thinking, tool
round trip, vision and all 2048 streamed generation tokens passed.
This smoke ran while a separate CPU build was active, so its timing
is not used as performance evidence. Raw files are in deploy/early.

VERDICT -> Keep R4 as the daily reference while screening R6/R7.

## 2026-12-01 09:14 UTC - R6 sampling through HTTP and prefill screens

CONFIG -> Matched R6 3b1b81742 serving arms with six preallocated slabs,
64-token optional snapshot spacing, 512/512 chunks and the same MTP
policy. Change only partition keys, then add shared penalty gathers.
The isolated prompt harness compares under a common allocation cap.

COMMAND -> window-v6.sh r6-warm:decode-screen+sampling-matrix
r6-keys:decode-screen+sampling-matrix r6-sampling:decode-screen+sampling-matrix
r6-prefill-ab-2048:7,4103,combined2048,2
r6-prefill-ab-long:9,29703,combined1024,1
r6-prefill-ab-sparse:9,29703,block4,1 r6-prefill-ab-merge:7,4103,merge_gate,2.
Raw evidence in window-20261201T085131Z. The sampling matrix covers
four concurrent requests at a time with top-k 0/1/8/20/64/96, greedy
with penalties, plain sampling, and positive/negative presence and
frequency penalties. Run each matrix with and without draft.

RESULT -> Control/partition/partition+shared sampled C1 medians
140.6/143.7/143.6 tok/s and C4 220.3/226.1/232.5 tok/s. Greedy C1
148.1/147.3/149.2 and C4 246.9/245.5/245.0 across the same arms.
Every arm matched all 30 output digests/counts and both candidates
matched all 16 complete matrix token-ID streams and finish reasons.
The full sampling improvement is smaller than the partition-only
microbenchmark ratio. The exact shared variation is +5.5% sampled C4.

RESULT -> On 4103 tokens, the 2048 combined arm took 2.361 s median
versus 2.901 s for baseline 512, with exact full logits, three draft
IDs/probabilities and eight continuation rows. This is a recipe
screen, including the GDN, expert and draft-absorption changes.
The 2048 allocation cap left 969 auto pages (two 200K streams budgeted).
The 29703-token combined 1024 arm also matched all hashes and used
20.053 s versus 23.153 s for baseline 512. Four-key page addressing
alone used 22.968 vs 23.169 s matched. Merge/gate alone was flat.
The server arms exited zero and each pair health check passed.

VERDICT -> Carry sampled partition+shared into the matched proposed
recipe. Qualify 2048 through HTTP, mixed-load, two 200K and pressure
recovery before selecting it. Keep page addressing isolated until the
endpoint impact repeats. Leave the page merge/gate fusion off.

## 2026-12-01 09:15 UTC - Upstream and quant identity checkpoint

CONFIG -> Retain TP2 GGUF, ISTA GSQ-RCO IQ3_XXS and the local Intel
kernels. Check the current TensorFold upstream and same-size quant
availability alongside the measured local changes.

COMMAND -> Read upstream stable v1.3.7 and main 23e389cc4 and compare
its XPU model loader, cache and collectives with the frozen fork.
Inspect the publisher's IQ3_XXS directory history and candidate size
and publisher quality measurements in the FLE release card.

RESULT -> The current upstream XPU path uses sharded MLX safetensors.
Port grammar ownership fix 5750e6fc0a independently. Its bounded OOM
fixture detects the earlier leak and passes after the port. The TP4
and FP16 collective changes do not cover this local TP2 F32 recipe.
The publisher IQ3_XXS directory shows the original upload for the
installed 75.84 GB pair. The community FLE IQ3_XXS listing is 79.48 GB
and reports lower BF16 KL on three publisher test texts. It is larger
and has no matched local accuracy result for this serving stack.

VERDICT -> Keep the local GGUF runtime and the qualified quant.
The FLE artifact needs a loader, VRAM capacity and local accuracy gate
before it can be compared as a serving candidate.

## 2026-12-01 09:26 UTC - Two-card handoff and recorded verifier

CONFIG -> R4 synthetic producer-peer stores, R7 exact partition-owned
draft scorer, R6 lazy full-logit serving-path oracle, and the R7
one-load verifier tool. R7 a5243740b native SHA256
aa3af626aa3b752094226ef313c28dc752e6093f0e290f9c9a2b9952d28e2fd4.
The verifier tool uses 4 streams x 2 fixed target rows and records
bucket 8. Model load, graph rebuild, forced-row output hashing and
lazy full-logit reconstruction are outside its timing samples.

COMMAND -> CAMPAIGN_COLLECTIVE=1 window-v7.sh r4-transport
r7-owned-micro r6-recordgate-lazy:1 r7-decode-ab-lazy4:lazy,4,2,24
r7-decode-ab-peer4:peer,4,2,24. Evidence in window-20261201T091521Z.

RESULT -> The peer transport completed 4000 exact replays with reset
and teardown checks. The compact draft scorer matched raw PV/PI/PS,
token and probability bits for physical owner assignments 0/1 and
1/2/4/7 rows, including crossing, nonfinite values and row guards.
The R6 record gate matched 128 full teacher logit rows, six argmax
fixtures, interleaved partial keep and serial/speculative tokens.
At C4, the repeated verifier controls were 22.328/22.345 ms with
22.136 ms lazy, and 22.322/22.395 ms with 22.253 ms producer-peer.
Each arm's full logits and target token picks matched. The two-card
health and compiled-collective checks passed and teardown was clean.

RESULT -> Upstream main advanced to 74ea6bc during the work. Its
recent changes are other backends, host tests and CUDA lazy saves
limited to unpaged caches. The shallow refs do not establish the
full fork ancestry. The latest tree still lacks the local GGUF,
paged RAM tier and captured TP2 implementation.

VERDICT -> Keep both handoff changes optional. Measure the draft
scorer and queue mode in actual requests. The verifier-only gains
from lazy full logits and producer stores are small. Avoid moving a
pending late draft across admission or eviction on eight physical
slots. Test the established early first-token hook separately.

## 2026-12-01 09:58 UTC - R6 solo chunk and recovery qualification

CONFIG -> R6 3b1b8174, same GGUF, eight 200K slots, six warmed
host slabs per card, exact sampling partition and penalty batch,
512-row busy prefill. Compare 1024 and 2048 solo rows. Then force
100 GPU pages to test recovery separately from the auto arena.

COMMAND -> window-v7.sh r6-proposed1024:decode-screen+prefill-screen+mixed+token-oracle+sampling-matrix
r6-proposed2048:decode-screen+prefill-screen+mixed+token-oracle+sampling-matrix+cache-branches+long-resident
r6-proposed2048-park:park-proof r8-micros. Evidence in
window-20261201T093446Z. Before pausing the daily unit, the quiet
authenticated R4 run measured 1630 and 1520 tok/s at 4K and 32K,
with 306 ms TTFT for the appended 32K prefix.

RESULT -> R6 1024 vs 2048 measured 1621/1625 vs 1696/1705 tok/s
at 4K, 1517 vs 1587 at 32K, and 1583 vs 1639 aggregate 4x4K.
The 32K follow-up remained about 304 ms. Greedy C1/C4 medians
were 147.64/248.79 and 149.64/250.76 tok/s. Sampled medians
were 143.03/232.92 and 142.99/232.92 tok/s. All 14 prefill
outputs, 20 oracle streams and 16 sampling-matrix streams matched.
Both arms measured 383 ms median in-flight SSE gaps in the
mixed test. One 2048-arm gap of 1.914 s aligned with a 1.900 s
optional prefix save. Earlier stage traces isolate pinning as a
large contributor on slab growth. Run a matched warm6/warm8 trace.

RESULT -> Auto used 969 pages for 496128 tokens. Two 194861-token
prompts returned their own markers. The follow-ups each reused
194854 tokens, reached 194998 prompt tokens and produced 512
tokens with 6.66 s of concurrent decode at 128.73 aggregate tok/s.
No parks were logged in the auto arena. The forced 100-page
C8 run completed 87 parks and 84 restores with no recorded errors.
All eight 300-token native streams matched their solo references.
Both arms passed post-health and native teardown exited 0.

RESULT -> R8 036605e3 raw page block4/dot4/one-exp and banked
selection passed on both cards, including exceptional values and
200K selection lengths. Sampling key, subgroup merge and direct
host output passed raw comparisons at four vocabularies including
124160. The isolated K20, four-row merge was about 23.1 to 9.2 us.
All 176 actual-shape BF16/F32 GEMM checks matched. Alternative
tiles usually lost or tied at 2048 and need matched fresh timing
before any shape-specific dispatch change. Pair post-health passed.

VERDICT -> R6 2048 is the qualified cutover candidate. Keep 512
busy rows and the existing RAM cache policy until matched latency
results. Advance the R8 page and sampling changes to real model
tests. Keep alternate dense GEMM tiles out of the serving profile.

## 2026-12-01 10:01 UTC - R6 enabled on the daily endpoint

CONFIG -> Qualified R6 3b1b8174, native SHA256
c0fd0d147ec138c576b88ee1266a299780f05bc312d36a0b9b9e77c87f25861c.
The existing canonical systemd drop-in selects the campaign env.
Keep the frozen TensorFold profile and the saved R4 env available.

COMMAND -> deploy/r6/cutover.sh, which selected the SHA-verified
profile before the qualification window restarted the daily unit.
Verify the actual binary in its systemd cgroup, /health, authenticated
/v1/models, dd_functional.py and kv_gate.py budget. Evidence in
deploy/r6 and window-20261201T093446Z.

RESULT -> The canonical unit is active. The authenticated endpoint
returned hotschmoe-dd first and the matching TensorFold research
alias. The live arena reports 969 pages, 496128 tokens, two 200K
resident streams and eight slots. Thinking, tool round trip, four
concurrent requests, vision and 2048-token HTTP streaming passed.

VERDICT -> Use R6 as the daily fallback during further optimization.

## 2026-12-01 10:03 UTC - Authenticated R6 timing

CONFIG -> The promoted R6 binary in the canonical service, reached
through the same authenticated frontdoor as the R4 live baseline.
Compare only the matching foreground workloads and record the
timestamps and live model IDs with each run.

COMMAND -> cpu-run --quiet compare-v4.py, prefill-screen and
decode-screen. Evidence in live-r6-20261201T100052Z. Verify the
prefill outputs against live-r4-20261201T093406Z.

RESULT -> R6 measured 1697/1715 tok/s on the 4K cold repeats,
1591 tok/s at 32K and 1643 tok/s aggregate for four cold 4K
prompts. The appended 32K follow-up took 305 ms. All 14 output
digests and matched token counts agree with the R4 live sample.
Across three decode repeats, C1 and C4 medians were 148.43
and 252.02 tok/s greedy and 143.54 and 236.26 tok/s sampled.
Model identity and the service health were checked at the endpoint.

VERDICT -> The cold prompt improvement reproduces on the live
endpoint. The prefill target remains open. Test the faster queue
and draft paths with the same model and request parameters.

## 2026-12-01 10:27 UTC - Decode queue split and 2048-row prefill profile

CONFIG -> R7 a5243740 under the R6 serving settings. Compare
ordered host drafting, out-of-order replay with device drafting,
host active head rows, and partition-owned host score. R8 036605e3
records named prefill kernels under the R6 solo chunk limit.

COMMAND -> CAMPAIGN_COLLECTIVE=1 window-v7.sh with r7-served,
r7-served-ooo, r7-served-owned-control, r7-served-owned and
r8-served-profile. Artifacts in window-20261201T100342Z.

RESULT -> Ordered medians greedy C1/C4 149.50/248.73, sampled
144.56/232.45 tok/s. OOO plus device drafts measured
173.94/246.50 and 168.79/222.88. All 30 timed output digests
and 36 native oracle streams matched. Both runs recorded zero
verify fallbacks. The active-head and owned-score medians were
148.95/250.45 and 150.28/253.50 greedy, 144.32/238.65 and
145.92/240.13 sampled. The scorer matched 30 timed outputs and
20 exact oracle streams against active head alone. All four exits
were clean and both-card and compiled-collective health passed.

RESULT -> Between named reports at 8 and 24 chunks, 30697 rows
took 18954 ms with profiling. Rank 0 sparse attention takes
3284 ms, followed by GDN at 1075, dense GEMM 1020, HC up 993,
HC down 914, sparse merge 744, IQ3_S routed up 699, QSA scores
656 and writeback/norm 559. The kernel intervals overlap across
ranks and the trace adds synchronization. The largest control
point remains sparse attention. Rank gaps include peer waits.

VERDICT -> Isolate OOO from device drafting on identical binaries.
Qualify C1 fast drafting alongside the shared host scorer. A
source ownership review found a retirement route that could
recycle a sequence with pending draft IDs. Advance the R9
retirement fix with cancellation and forced-park tests. Screen
exact sparse merge and QSA changes on a full prefill workload.

## 2026-12-01 10:33 UTC - Return the daily profile to 1024 rows

CONFIG -> R8 standalone exact prefill with one load, production
ISTA IQ3_XXS and PLE, INT8 pages, TP2, recorded gate and the same
GDN2/expert2/MTP-absorb optimized configuration. Change prompt
chunking only. A/B/A digests cover the full final-prefill logit
row, first drafts and eight forced continuation rows.

COMMAND -> r8-prefill-ab-short for p7 4103, r8-prefill-ab-long
for t30k 29703, window-20261201T100342Z. Compare combined2048
with combined512. While the research window held the cards,
verify the R4 binary SHA and atomically select the saved R4 env
for the runner's next canonical service start. Check the actual
binary, /health and authenticated /v1/models after restart.
Evidence in deploy/restore-r4-after-raw.

RESULT -> The 4103-token fixture matched all digests. For 29703,
the 512-row baseline digests match either side of the candidate,
while 2048 rows alter the final logits, drafts and continuations.
Measured 22.29/22.30 s for the controls and 18.65 s for the wider
arm. Earlier 32K and near-195K HTTP checks were successful, but
they do not establish full logit equivalence across prefill shapes.
The R4 unit and its eight-slot authenticated endpoint were verified
at 10:42 UTC, after the test server exited and pair health passed.

VERDICT -> Hold the production profile at qualified R4 1024 while
testing narrower partial spans. The failing fixture's last span
is 1031 rows under 2048 versus 7 under 512. The shorter fixture
ends in 7 rows in both arms. R9 explicitly screens this threshold
hypothesis against aligned long cases and final rows in both paths.

## 2026-12-01 10:52 UTC - Independent attention and expert kernel checks

CONFIG -> R9 cb5ca4a5, native SHA256
cabff86328875c14ddba34c2e7850cda2a28df48eaca96828196970169b26929.
Keep all new kernel selectors default off. Check the QSA score
SLM transpose and ordered sparse merge block loads on each card.
Check IQ3_S and IQ3_XXS with raw and split weights, cap32 and
cap64. Time dispersed, rotating expert groups at R1/4/8/16.

COMMAND -> build.sh campaign-r9 xpu-native xpu-fn-record-gate
xpu-fn-pf-profile xpu-fn-pages-test xpu-fn-gguf-test. Run r9-micros
in window-20261201T104936Z with two independent one-card leases.
Prior R8 prefill fixtures are in window-20261201T100342Z.

RESULT -> Both page formats, multiple row counts, permuted pages,
query offsets and guard cells match the QSA reference byte for
byte. Sparse merge compares the BF16 output and guards exactly.
All 272 real-weight IQ3 correctness cases pass for q8 bytes and
F32 intermediates. The timed shapes are within about 2% of
control, with mixed direction. The pair health gates pass.
R8 at 29703 rows matched raw outputs for block4, dot4, one-exp
and banked QSA. Their wall changes at 512 rows were all under 1%.

VERDICT -> Leave cyclic IQ3 scheduling off. Advance transpose and
block-load merge to the full-model screen. Use the same long
fixture at three lengths to isolate partial-tail numerics.

## 2026-12-01 10:59 UTC - Exact long prefill with partial spans split

CONFIG -> R9, same t30k token array, one model load. A/B/A compares
the 512-row combined control with full 2048-row passes and smaller
partial spans processed in 512-row steps. Use the same eight forced
continuation IDs and hash the entire first row and draft outputs.

COMMAND -> window-v8.sh
r9-prefill-ab-tails:9,28679+29191+29703,combined2048_tail,1.
Evidence in window-20261201T104936Z/r9-prefill-ab-tails.

RESULT -> Exact at 28679, 29191 and 29703 tokens. The respective
control-pair median durations were 21.58, 21.90 and 22.31 s.
The candidate took 17.99, 18.40 and 18.86 s. The 29703-length
control digest also matches the earlier failing arm's controls.

VERDICT -> The tail change resolves the observed numerical
difference in this fixture. Test 90K, HTTP cache branches and
near-200K residency before selecting it for the daily service.

## 2026-12-01 11:20 UTC - Faster sole drafting with shared score retained

CONFIG -> R9 at 1024 solo/512 busy, same eight slots and
weights. Compare compact host scoring, OOO with host drafting,
ordered device drafting, and ordered device drafting only for a
sole active stream with compact host scoring for shared rounds.
Retirement drains and discards a pending device draft before its
physical sequence returns to the allocator.

COMMAND -> run-r9-window.sh, window-20261201T104936Z.
Repeat the coding rates, exact native IDs, sampling matrix and
26 cancel/reuse streams spanning C1, C4 and C8. Compare compact
host and hybrid outputs directly on the same binary.

RESULT -> Median greedy C1/C4 and sampled C1/C4 were
149.73/253.36 and 143.63/227.81 for compact host;
151.35/251.71 and 146.36/239.79 for OOO host;
170.08/251.85 and 164.52/218.58 for ordered device;
169.70/250.41 and 164.34/239.72 tok/s for hybrid.
Hybrid matched 30 timed digests, 20 standard native streams,
16 matrix streams and 26 cancel/reuse streams. Five retiring
slots explicitly discarded pending device drafts. Sampled C4
overlap lasted 9.66-10.09 s on the three repeats. Both mixed
markers matched; median SSE gaps were 382-383 ms and maxima
396/419 ms. One 6-to-7 slab reserve took 327.7 ms. No recorded
fallbacks, clean native exits and paired collective post-health.

RESULT -> Upstream advanced to 13a0ea4e. The 26 changes since
74ea6bc cover image LoRA, Metal Inkling and Kolibri, with no
changed Flash-Next XPU files. Evidence in
upstream-13a0ea4-compare.json. The optional GDN DPAS scan rounds
intermediates and uses a 64-row-padded output without guarding
arbitrary unaligned capacity. Keep the current exact J2 path.

VERDICT -> Advance hybrid drafting to the integrated pressure
and live checks. Assess cached tail latency with warmed slabs.

## 2026-12-01 11:30 UTC - Prefill transport exposure and small-shape limit

CONFIG -> R9, opt-in per-rank device timestamps immediately
before and after each prefill reduction, calibrated to host time.
The matcher separately screens 256 busy rows and the two optional
attention kernels without timing instrumentation.

COMMAND -> r9-transport-profile:prefill-screen,
r9-prefill-ab-boundary:8,2048,combined256,1 and
r9-prefill-ab-pages:9,29703,qsa_transpose+merge_block,1 under
window-20261201T104936Z. Subtract cumulative reports at 8 and 24
chunks to focus on the 30.7K-row span.

RESULT -> 1536 reductions, 2885.52 ms after the later producer
stamp, 971.51 ms producer skew and 59.74 ms host append over
18961.3 ms instrumented wall. The first quantity includes the
producer barrier, push, peer wait and local sum. It does not
separate the copy from the synchronized consumers. 256 rows
changed draft hashes on the 2048-token fixture and took 1.555 s
versus 1.312/1.325 s at 512. Main logits and the forced
continuation matched in that case. Both attention arms matched
the 29703-row oracle; changes in overall time were below 0.2%.

VERDICT -> Retain 512 busy rows and the established attention
paths. Test R10's opt-in MoE producer peer stores on whole-model
wall and exact outputs. The ready stamp will occur after the
fused stores, so transport phase comparisons alone cannot rank it.

## 2026-12-01 11:40 UTC - Direct MoE peer stores on full prompts

CONFIG -> R10 cb723c1d, diagnostic SHA256
f73cb49eede6f441bd149e0e74916a21e63b47aca47ee58007b65d00c37e0f63.
The existing MoE combine writes local and peer partials, then
signals the existing ordered TP2 collective. Compare the same
2048-row partial-tail recipe with the peer store off/on/off.

COMMAND -> window-v9.sh
r10-prefill-ab-peer:9,4103+29703,prefill_moe_peer,1. Evidence in
window-20261201T113436Z. Both cards and compiled collectives were
checked before and after this arm.

RESULT -> At 4103 rows, controls took 2.361/2.364 s and the
candidate took 2.321 s. At 29703, controls took 18.759/18.763 s
and the candidate took 18.470 s. Full first logits, draft IDs
and probabilities, and eight continuation rows matched in both
cases. Both-card health and cleanup passed. The candidate saves
about 1.6-1.7% on this whole-model diagnostic.

VERDICT -> Candidate for the integrated profile if the wider
prompt shape passes the long oracle. Require actual HTTP rates,
large-context KV residency, forced recovery and post-health.

## 2026-12-01 11:47 UTC - Partial-tail prefill at 89607 tokens

CONFIG -> R9 cb5ca4a59; same binary and IQ3_XXS model, ordered
TP2, int8 pages and recorded decode. Compare the optimized
512-row reference against full 2048-row chunks with partial
spans split to at most the existing 512-row busy width.

COMMAND -> window-v9.sh
r9-prefill-ab-90k:8,89607,combined2048_tail,1, in
window-20261201T113436Z, with both-card post-health.

RESULT -> A/B/A prompt times were 70.824/60.263/70.569 s.
Full first logits, draft IDs and probabilities and eight forced
continuation rows matched exactly. Both cards passed post-health.

VERDICT -> Advance the split-tail schedule to matched HTTP
testing and full two-stream residency. Build the peer-store
server after the timed window to keep the CPU comparison quiet.

## 2026-12-01 11:54 UTC - Served 1024 and 2048-row prefill

CONFIG -> R9 cb5ca4a59. Same binary, model, 512 busy rows,
ordered playback and sampled partition keys. Change solo width
from 1024 to 2048 and select the small-partial-tail path.

COMMAND -> window-v9.sh r9-served:decode-screen+prefill-screen
r9-served2048-tail:prefill-screen+cache-branches, under
window-20261201T113436Z. Compare the prefill cases by prompt and
completion counts, finish reasons and output-text digests.

RESULT -> The 14 text outputs matched. Cold 32K TTFT was
21.599 vs 20.776 s (1515 vs 1575 tok/s). Cold 4K C1 repeated
2.501-2.505 vs 2.556 s (1623-1625 vs 1590 tok/s). C4 four
cold 4K prompts completed first tokens in 10.243 vs 10.433 s.
32K cached TTFT was 304 vs 304 ms. Cache branches passed, both
servers exited cleanly and both cards passed post-health.

VERDICT -> The wider schedule benefits long prompts and has a
small-prompt cost on these fixtures. Test the combined peer
store profile against the previous live profile and retain the
512-row concurrent chunk setting.

## 2026-12-01 11:59 UTC - Out-of-order replay with hybrid drafting

CONFIG -> R9 cb5ca4a59, 1024 solo and 512 busy. Keep shared
drafts on the measured host route and select device drafts for
the sole active lane. Compare out-of-order replay with the
earlier out-of-order host and ordered hybrid runs on this binary.

COMMAND -> window-v9.sh
r9-hybrid-ooo:decode-screen+token-oracle+sampling-matrix,
window-20261201T113436Z. Controls in window-20261201T104936Z.

RESULT -> Median greedy C1/C4 173.92/254.02 tok/s, sampled
168.40/238.78. Out-of-order host was 151.35/251.71 and
146.36/239.79; ordered hybrid was 169.70/250.41 and
164.34/239.72. All 30 timed outputs and 36 native oracle streams
matched the controls. Exit was clean. Both cards and the
compiled collective passed post-health.

VERDICT -> Advance out-of-order hybrid to integrated correctness
and forced-park gates. It gives about 15% C1 over the same queue
with host-only drafting and 2.5% over ordered hybrid. The shared
sampled rate is within 0.5% of either control.

## 2026-12-01 12:07 UTC - Subgroup sampling and direct host output

CONFIG -> R8 036605e3, fixed 1024 solo and 512 busy. Sampled
partition keys and batched penalties in both arms. Change only
the subgroup merge and direct host candidate output.

COMMAND -> window-v9.sh r8-sampling and r8-sampling-both, each
with decode-screen, sampling-matrix and sample-profile, under
window-20261201T113436Z. Aggregate FN_SAMPLE_PROFILE timings for
all-sampled windows over four rows using sample-phases.py.

RESULT -> For 1536 windows per arm, mean sample draw fell from
799 to 740 us, about 59 us of a 19.3 ms verifier. Sampled C1/C4
medians were 144.05/237.44 vs 143.87/235.48 tok/s. All 30 HTTP
output digests and 16 native ID streams matched. Both arms
exited normally and both cards passed post-health.

VERDICT -> Keep the established sampler. The phase-level gain
was small relative to verification and the HTTP run showed no
throughput benefit on these fixtures.

## 2026-12-01 12:19 UTC - Move host tier reservation off request path

CONFIG -> R8 036605e3, automatic int8 page arena, 1024 solo and
512 busy. Compare six and eight 1 GiB host slabs per card.

COMMAND -> window-v9.sh r8-served-warm6 and r8-served-warm8,
using matched decode-screen, prefill-screen and mixed suites with
cache phase timing, in window-20261201T113436Z.

RESULT -> Both arms reproduced 14 prompt-screen and 30 decode
outputs. Median decode throughput changed less than 0.3% on all
four rows. For the two overlapping 29442-token prefills, median
decode gaps stayed at 381-384 ms. Worst gaps were 400/1542 ms
with six slabs and 397/399 ms with eight. The six-slab second
save grew the tier to seven slabs and took 1402 ms to reserve.
The eight-slab arm recorded no such allocation during these
requests. Reservation at startup rose from 4.51 to 7.90 s;
the extra four slabs consume 4 GiB across the two ranks. Both
arms exited normally and both cards passed post-health.

VERDICT -> Preallocate eight per card for the integrated arm.
Tail spikes can still occur if a later workload grows beyond
the initial tier allocation.

## 2026-12-01 12:22 UTC - Publish the first token before drafting

CONFIG -> R8 036605e3, eight warm slabs/card and otherwise
matched behavior. Publish the already-selected first token
ahead of initial MTP work on the native non-root-copy path.

COMMAND -> window-v9.sh r8-served-warm8:...+first-token and
r8-first-before:first-token+token-oracle, window-20261201T113436Z.
Compare first-token cases at C1/C4, cap 1/128 and greedy/sampled,
including cancellation and reuse. Use the R9 compact control
for exact native token IDs.

RESULT -> All 97 first-token suite outputs and 20 native ID
streams matched. Median C1 TTFT at cap 128 fell about 6 ms in
both modes. At C4 cap 128 the median across repeats for the last
stream's first event was 793 vs 779 ms greedy and 791 vs 747 ms
sampled. All eight timing groups improved. Both cards passed
post-health and the process exited cleanly.

VERDICT -> Include the setting in the integrated arm. Repeat
the first-emission, cancel and full-ID gates under the final
replay and draft settings before cutover.

## 2026-12-01 12:50 UTC - Integrated R10 two-card qualification

CONFIG -> R10 cb723c1d, native SHA256
452d61b13db56e27a89c398c2bdd334e45d98a08dba4e9d11205e28f82319d9f.
2048 solo with 512-row partial spans and 512 busy, peer-store
MoE, out-of-order recorded verification, device draft chain for
a sole lane and measured host drafts for multiple lanes. Publish
the first selected token ahead of drafting. Warm eight host slabs
per card. Eight 200000-token slots, automatic int8 KV arena.

COMMAND -> build.sh campaign-r10 xpu-native; stage-final.sh ooo
2048 8 0 1 1; run-final-window.sh, window-20261201T123000Z.
The pressure arm changes only the page ceiling to 100. Pre and
post both-card and compiled collective checks are preserved.

RESULT -> 62 native streams matched across token oracle, sampling
matrix, and cancel/reuse. All 97 first-token, 30 timed decode and
14 prefill text outputs matched. Greedy C1/C4 medians were
173.52/253.96 tok/s; sampled 168.73/238.62. Target-only was
85.78/239.75 greedy and 84.86/233.14 sampled. Cold 4K was
1611/1625 tok/s, 32K 1607 and four cold 4K prompts 1586. A 32K
cached follow-up took 299 ms. Two 29442-token prefills overlapped
an active decoder, which had max gaps of 391/392 ms.

RESULT -> The auto arena held 967 pages, with budget for two 200K
streams. Two 194861-token prompts stayed in VRAM. Each cached
194854 of the 194998-token follow-up, with 6.54 s output overlap
at 131.38 tok/s aggregate. At C4 and 19K each, cached follow-ups
overlapped for 10.21 s at 224.47 tok/s. The 100-page pressure arm
recorded 80 parks, 77 snapshot restores and zero errors. All eight
300-token continuations matched their full solo token IDs. Both
servers exited 0 and both-card and collective post-health passed.

VERDICT -> R10 passed the lab release checks. Start the identical
hashed profile in the canonical service and complete authenticated
smoke and mixed traffic before claiming live stability.

## 2026-12-01 12:52 UTC - Cut over the canonical daily service

CONFIG -> The exact R10 profile from qualification, including
2048/512 prefill, eight warm host slabs/card, and automatic int8
page budgeting. Install the profile under the existing canonical
60-tensorfold.conf drop-in, without changing the frontdoor or
model names. Keep the prior R4 and frozen a4b1394c profiles available.

COMMAND -> cutover-final.sh inside the final idle window after
both research processes exited and GPU post-health passed. Check
profile source hashes, binary hash and cgroup executable, then
authenticated /v1/models and dd_functional.py. Artifacts in
deploy/final and window-20261201T123000Z/daily-health.json.

RESULT -> The primary model is hotschmoe-dd, with the TensorFold
IQ3_XXS research alias present. Thinking, vision, a tool round
trip, four concurrent requests and a 2048-token coding stream
passed through port 18080. The live auto arena held 969 pages
(496128 tokens) with budget for two 200K streams. The canonical
unit is active, enabled and running the candidate executable.

VERDICT -> R10 is live. Measure the authenticated endpoint and
monitor the mixed-traffic soak on this exact process.

## 2026-12-01 12:55 UTC - Authenticated R10 performance

CONFIG -> Live canonical R10 unit behind the authenticated
18080 frontdoor. Check the staged profile, process executable,
binary SHA and aliases before timing. Timed sends start while
the endpoint is idle, under the quiet CPU lease.

COMMAND -> run-live-final.sh 60; compare-v4.py prefill-screen,
decode-screen and target-screen, then release_traffic.py.
Evidence in live-final-20261201T125231Z. Compare HTTP output
digests, token counts and finish reasons to the R10 lab window.

RESULT -> Cold 4K at 1610/1618 tok/s, 32K at 1600 tok/s and four
cold 4K prompts at 1583 tok/s aggregate. The 32K cached follow-up
took 301 ms with 32726/32768 tokens reused. Greedy C1/C4 medians
were 173.34/253.92 tok/s; sampled 168.83/236.47. With drafting
disabled per request, greedy C1/C4 reached 85.57/239.93 and
sampled 84.80/229.00. Every one of the 54 output digests matched
its lab run. The live mixed-traffic soak started at 12:55:27 UTC
with up to four clients for 58 minutes before drain.

VERDICT -> The live endpoint reproduces lab throughput and
correctness on the matched screens. C4 exceeds 200 tok/s on these
drafted and target-only workloads; cold prefill remains below
2000 tok/s and target-only C1 below 100 tok/s.

## 2026-12-01 13:27 UTC - Short-request tail under long prompt load

CONFIG -> R10 canonical live service, unchanged settings during
the C4 synthetic release soak. Examine unusually slow first
tokens on small text-only streaming requests.

COMMAND -> Correlate soak/requests.jsonl with the TensorFold
request-completion and cache-copy logs. Read lane_host_fill.zig,
xpu_lane_prompt.zig, xpu_flashnext_evict.zig and
xpu_flashnext_cache.zig, with an independent read-only review.

RESULT -> A 1168-token chat under three concurrent requests took
51.459 s to first token, with 0.795 s logged queue wait and
25.322 ms for the eventual two-token prefix snapshot restore.
The restore and the first short prefill occurred after alternating
2048-row chunks from two long prompts. A second 591-token chat
with 458 cached tokens took 14.828 s, queue wait 0.713 s and
restore 25.050 ms. Both requests returned HTTP 200 and
completed their output streams.

VERDICT -> The copy timers cover only the started transfers.
The dominant wait is after admission and before first prompt
progress. Source permits contention from in-flight saves and
optional mirrors, and the scheduler counts even a failed fill
attempt toward aging of competing fills. These mechanisms are
plausible; the observed requests have no per-call trace to
distinguish them. A targeted replay harness is staged. For
causal attribution, capture TF_LANE_TRACE and XPU_FN_CACHE_TIMING
in a lab window with per-reason wait counters.

## 2026-12-01 13:53 UTC - Live mixed-traffic soak

CONFIG -> R10 serving on the canonical authenticated endpoint,
same cgroup executable and PID as the release screens. Four
synthetic clients send agent, chat, document QA and image turns
with the configured context, sampling and reasoning options.

COMMAND -> release_traffic.py via run-live-final.sh, 58 min from
12:55:27 to 13:53:27 UTC. Full reports in
live-final-20261201T125231Z/soak/summary.json and summary.txt.

RESULT -> PASS. All 184 requests completed, with peak C4, 154
complete streaming responses, 120 valid tool calls, 12/12
document answers and 19/19 images correct. 111 of 140 follow-ups
had a cached prefix; the average cached fraction across all
follow-ups was 60.7%. Maximum prompt plus response allowance was
98358 tokens. No fatal server lines, process swap or service
restarts. VRAM stayed flat on both cards. The only warning was
agent follow-up TTFT p99 of 55.2 s versus the 30 s diagnostic
threshold.

VERDICT -> Keep the qualified R10 profile live. Throughput,
output and health gates passed. The mixed-workload first-token
tail remains an open performance issue.

## 2026-12-01 13:55 UTC - Reproduce short-request delay on R10

CONFIG -> Same live R10 process after soak drain. Send one short
prompt alone, then admit a similar short prompt four seconds
after two cold long prompts begin. Use distinct recovery codes
and check each response.

COMMAND -> cpu-run --quiet compare-short-behind-long.py, using
the authenticated 18080 endpoint. Evidence in
live-final-20261201T125231Z/short-behind-long and the matching
TensorFold server log lines.

RESULT -> Solo, 1185 tokens with two cached, reached first token
in 0.833 s. With 51286- and 44830-token prompts in flight, the
1186-token request with two cached reached first token in
26.048 s, of which only 0.806 s was logged queue time. All four
recovery codes matched. The 44830-token prompt reached its first
token 1.946 s before the short request. The log shows 2048-row
prefill progressing on one long prompt, then two prefix restores
of 21/39 ms and the first rows of the short and other long prompt.

VERDICT -> Short-request first-token delay reproduces on demand
with a small C3 replay. The wait precedes the eventual snapshot
transfers. Preserve the live profile and the replay evidence.
