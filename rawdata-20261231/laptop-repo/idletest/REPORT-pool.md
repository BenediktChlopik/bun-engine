# What stays unused in the cluster

Measured 2026-12-31 17:03, a look every 2 s, while the model was loaded (qwen4-2060, qwen4-all). No request was sent for this: it is what normal use left over.

qwen4-2060 is one model split over several PCs (RPC, "cluster pcs"), so a PC does not stand for a model of its own. One chat goes through them one after
the other: a card that rests while the model answers is often waiting for its turn, which is not room for more work on that chat. With two chats or
more they can compute at the same time. A helper on which a game runs is left out by the cluster, and what its figures show meanwhile is the game.

PCs at work at the same time: none 0 %, 1 100 %, 2 0 %, 3 0 % of the time.
Of all the time of all 3 PCs together, 67 % was at rest.

Left out, no answer through SSH: me@laptop (ssh: connect to host laptop port 22: Connection refused)

## this PC

Watched 10.0 min. At work 0 % of the time, at rest 100 %.
In the split model it runs the cluster and computes the first layers.

| left unused | at rest | at work | all the time |
|---|---|---|---|
| card 0: video memory free | 0.9 of 6.0 GB | - | 0.9 of 6.0 GB |
| card 0: idle by "utilization" | 100 % | - | 100 % |
| card 0: memory bus idle | 100 % | - | 100 % |
| card 0: PCIe in use | 0 MB/s | - | 0 MB/s |
| CPU idle | 99 % of 16 threads | - | 99 % of 16 threads |
| RAM free | 10.4 of 15.0 GB | - | 10.4 of 15.0 GB |
| swap in use | 3.9 GB, 0.0 MB/s moved | - | 3.9 GB, 0.0 MB/s moved |
| SSD idle (busiest disk) | 99 % | - | 99 % |
| SSD read / written | 0.0 / 0.1 MB/s | - | 0.0 / 0.1 MB/s |
| network in use | 0.0 MB/s of 125 | - | 0.0 MB/s of 125 |
| disk space free | 76 GB | - | 76 GB |

## gredo11@192.168.x.x

Watched 10.0 min. At work 100 % of the time, at rest 0 %.
In the split model it has the model files and computes the last layers.
Card 0 did not draw 76 % of its power limit, over all the time.

| left unused | at rest | at work | all the time |
|---|---|---|---|
| card 0: power not drawn | 131 of 170 W (77 %) | 129 of 170 W (76 %) | 129 of 170 W (76 %) |
| card 0: video memory free | 3.6 of 12.0 GB | 3.6 of 12.0 GB | 3.6 of 12.0 GB |
| card 0: idle by "utilization" | 99 % | 86 % | 86 % |
| card 0: memory bus idle | 99 % | 95 % | 95 % |
| card 0: PCIe in use | 31 MB/s | 32 MB/s | 32 MB/s |
| CPU idle | 96 % of 16 threads | 97 % of 16 threads | 97 % of 16 threads |
| RAM free | 9.7 of 23.3 GB | 10.0 of 23.3 GB | 10.0 of 23.3 GB |
| swap in use | 2.5 GB, 0.0 MB/s moved | 2.5 GB, 0.0 MB/s moved | 2.5 GB, 0.0 MB/s moved |
| SSD idle (busiest disk) | 96 % | 98 % | 98 % |
| SSD read / written | 0.0 / 11.7 MB/s | 0.3 / 1.7 MB/s | 0.3 / 1.8 MB/s |
| network in use | 0.0 MB/s of 125 | 0.3 MB/s of 125 | 0.3 MB/s of 125 |
| disk space free | 24 GB | 24 GB | 24 GB |

## root@192.168.x.x

Watched 10.0 min. At work 0 % of the time, at rest 100 %.
In the split model it a helper that computes layers in the middle.
Card 0 did not draw 92 % of its power limit, over all the time.

| left unused | at rest | at work | all the time |
|---|---|---|---|
| card 0: power not drawn | 119 of 130 W (92 %) | - | 119 of 130 W (92 %) |
| card 0: video memory free | 2.2 of 6.0 GB | - | 2.2 of 6.0 GB |
| card 0: idle by "utilization" | 100 % | - | 100 % |
| card 0: memory bus idle | 99 % | - | 99 % |
| card 0: PCIe in use | 0 MB/s | - | 0 MB/s |
| CPU idle | 97 % of 12 threads | - | 97 % of 12 threads |
| RAM free | 24.5 of 31.3 GB | - | 24.5 of 31.3 GB |
| swap in use | 5.8 GB, 0.0 MB/s moved | - | 5.8 GB, 0.0 MB/s moved |
| SSD idle (busiest disk) | 100 % | - | 100 % |
| SSD read / written | 0.0 / 0.2 MB/s | - | 0.0 / 0.2 MB/s |
| disk space free | 59 GB | - | 59 GB |

How to read it: a card that waits draws less, so "power not drawn" says most about computing left over; it is not exact, and a card at rest
still draws a little. "Utilization" and a busy CPU count waiting in a loop as work. A number that a PC does not tell is left out.
