# Hardware notes

## The box

| Part | Detail |
|---|---|
| Chassis | Gigabyte G250-G51, 2U, eight double-width GPUs behind four PLX PEX8747 PCIe switches |
| GPUs | 8× AMD Radeon Instinct MI60, 32 GB HBM2 each, gfx906 |
| CPUs | 2× Intel Xeon E5-2630 v4 (Broadwell-EP, 10 cores each, AVX2, no AVX-512) |
| RAM | 768 GB DDR4 across both sockets |
| Storage | spinning disks only, about 113 MiB/s sequential |
| Host link | PCIe 3.0 x16 per GPU; the engine measures about 13 GB/s per card |
| Power | 120 V wall circuit; each PSU is rated 1000 W on 100–127 V input |

The disks are the slowest part by far. A cold load of the full model set (463 GB of GGUF shards, Engram tables and
drafter) takes over an hour. The start script therefore locks every file in the page cache, and nothing reads from
the disks while the model runs. With the cache warm, a restart takes about 2.5 minutes.

## Power on 120 V

Eight MI60s at their 225 W default draw 1.8 kW on the GPUs alone, which leaves no headroom on two PSUs rated
1000 W each at 120 V. The cards are capped at 150 W at every boot by `deploy/power/mi60-power-cap.service`, and the
start script refuses to launch the engine until every card reports a cap of 150 W or less.

```sh
sudo install -m 755 deploy/power/mi60-power-cap /usr/local/sbin/
sudo install -m 644 deploy/power/mi60-power-cap.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now mi60-power-cap.service
cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap   # 150000000 on each MI60
```

What the cap costs: on Maya v1.2.21, a 32K-token cold read ran at 413 tokens/s at 225 W and about 300 tokens/s at
150 W. Decode with UD-Q4_K_XL is bound by memory and PCIe traffic and is barely affected. Maya-M keeps every expert
in VRAM, so its decode waits on the GPUs themselves; all Maya-M numbers here are at 150 W. On 200–240 V the PSUs
carry the full 225 W per card.

## A card that dropped off the bus

Twice, during prompt reads of about 285K tokens at 225 W, one card raised `ERREVENT_ATHUB_INTERRUPT`. amdgpu's RAS
handling then disabled all eight GPUs until a reboot. Both times it was the same card, behind the same PLX switch.

What fixed it:

1. Reseating both cards in that riser cage. They went back in swapped positions, so a repeat would show whether the
   fault follows the card or the slot.
2. The 150 W cap above.

There has been no ATHUB or other fatal PCIe error since. One PLX upstream port, on a different switch, logs a steady
trickle of corrected `RxErr` events; they predate the fault, AER corrects every one, and the link stays at full
width and speed.

Commands for finding which physical slot a PCI address sits in:

```sh
sudo dmidecode -t slot | grep -E 'Designation|Bus Address'
lspci -tv                                   # switch layout
sudo lspci -vv -s <bdf> | grep -E 'LnkSta|Serial'
journalctl -k | grep -iE 'amdgpu|ras|athub|aer'
```
