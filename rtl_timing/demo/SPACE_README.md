---
title: A proof as the reward - RTL timing closure
emoji: ⏱
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---

Writeup and demo for a post-trained Ministral 3 14B that rewrites slow Verilog into faster Verilog, scored by
formal equivalence proof and critical-path delay after synthesis, for combinational and clocked modules alike. Made for the White Circle Halo Competition.

The page shows the results, every eval task with the base and tuned models' answers, and a live checker that
proves a pasted rewrite equivalent and times it. The model itself does not run here.
