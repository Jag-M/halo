---
title: A 14B model that closes chip timing, results and demo
emoji: ⏱
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---

Results and demo for Ministral 3 14B post-trained with Halo. It takes a Verilog circuit that violates design
timing and rewrites it into one that is faster. Every accepted rewrite synthesizes to real gates and is
formally proven to behave exactly like the original circuit. Made for the White Circle Halo Competition.

The page shows the results, every eval task with the base and tuned models' answers, and a live checker that
proves a pasted rewrite equivalent and times it. The model itself does not run here.
