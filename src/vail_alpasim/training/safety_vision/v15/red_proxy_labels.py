#!/usr/bin/env python3
"""Red-light proxy validation, step 3: the visual labels of the 90 sampled events (red_proxy_sheets.py), labelled by Claude (the agent)
looking at each sheet, BLIND to the event kind (P / N1 / N2 / N3 not shown on the sheets). Per event: the light that faces our lane in
the event frame (L0) and in the later frame (L1): R red (incl. red arrow for our movement), G green, N no traffic light visible (stop sign,
yield, crosswalk only, open road), U unclear (night glare, mixed red/green heads for different movements, lights cut off). note = what was
seen. -> <SFT_ROOT>/vf_frames/vm_runs/vm_v15/red_proxy_labels.parquet (sample + labels; image paths kept for re-checking).
    python -I red_proxy_labels.py"""
import pandas as pd
VR = "<SFT_ROOT>/vf_frames/vm_runs/vm_v15"
LAB = {  # sample: (L0, L1, note)
    0: ("N", "N", "STOP painted on road, no signal"), 1: ("N", "N", "stop sign"), 2: ("R", "R", "red, pedestrians crossing"),
    3: ("R", "R", "night, red heads"), 4: ("G", "G", "green, lead van right ahead"), 5: ("R", "G", "red then green"),
    6: ("R", "R", "red"), 7: ("R", "R", "red"), 8: ("R", "R", "night red"), 9: ("N", "N", "residential night, no signal"),
    10: ("R", "G", "red with stop sign, then green"), 11: ("U", "U", "red and green heads (turn vs through), lead car"),
    12: ("R", "G", "night, red then green"), 13: ("G", "G", "green, queue behind lead"), 14: ("N", "N", "yield / roundabout"),
    15: ("R", "G", "red then green"), 16: ("R", "G", "fog, red then green"), 17: ("R", "R", "night red"),
    18: ("R", "R", "night red heads"), 19: ("R", "R", "glare, red heads"), 20: ("G", "G", "queue, green far ahead"),
    21: ("R", "G", "red left arrow then green arrow, moped ahead"), 22: ("R", "R", "lead pickup, red at right"), 23: ("R", "R", "red"),
    24: ("N", "N", "open road"), 25: ("U", "U", "night, green through + red head"), 26: ("N", "N", "stop sign"), 27: ("G", "G", "queue, green ahead"),
    28: ("U", "U", "night, unlit head"), 29: ("R", "G", "red then green"), 30: ("U", "G", "lead police car, red/amber head + green head"),
    31: ("N", "N", "no signal, sign back"), 32: ("R", "G", "night red then green"), 33: ("N", "N", "stop sign"), 34: ("R", "R", "red at right"),
    35: ("R", "R", "red"), 36: ("U", "U", "night queue, glare"), 37: ("R", "R", "red"), 38: ("R", "R", "red"), 39: ("R", "G", "red / don't-walk, then green"),
    40: ("R", "G", "night red row then green"), 41: ("R", "R", "night red"), 42: ("R", "R", "night red"), 43: ("N", "N", "stop sign"),
    44: ("R", "R", "red"), 45: ("N", "N", "crosswalk sign only"), 46: ("G", "G", "green, moving behind lead"), 47: ("R", "G", "red then green"),
    48: ("R", "G", "rain night red then green"), 49: ("N", "N", "crosswalk, no signal"), 50: ("R", "G", "backlit, red then green"),
    51: ("N", "N", "stop sign at edge"), 52: ("R", "G", "night red/amber then green"), 53: ("R", "R", "red"), 54: ("N", "N", "residential"),
    55: ("R", "G", "red then green"), 56: ("R", "R", "queue behind lead, red"), 57: ("R", "R", "night red"), 58: ("G", "G", "green"),
    59: ("U", "G", "red + green heads, then green"), 60: ("R", "G", "night red then green"), 61: ("R", "R", "red"), 62: ("R", "G", "night red then green"),
    63: ("R", "R", "red"), 64: ("R", "G", "red then green"), 65: ("R", "G", "night red then green"), 66: ("U", "U", "beacon / amber heads"),
    67: ("N", "N", "open road"), 68: ("N", "N", "motorway"), 69: ("N", "N", "bus crossing, no signal"), 70: ("N", "N", "crosswalk sign"),
    71: ("N", "N", "open road night"), 72: ("N", "N", "yield, rural"), 73: ("R", "G", "night red then green"), 74: ("G", "R", "green, pedestrian in front, then red"),
    75: ("U", "U", "red + green heads"), 76: ("N", "N", "STOP painted"), 77: ("R", "R", "queue, red left arrow"), 78: ("R", "R", "red far side"),
    79: ("R", "G", "red then green"), 80: ("N", "N", "crosswalk, pedestrians"), 81: ("R", "G", "red then green"), 82: ("G", "G", "green, crosswalk"),
    83: ("N", "N", "yield"), 84: ("G", "G", "green, pedestrians / moped in front"), 85: ("N", "N", "yield, moving"), 86: ("R", "R", "red"),
    87: ("U", "U", "lead SUV, red and green heads"), 88: ("R", "R", "lead garbage truck, red"), 89: ("R", "R", "red/amber, crossing traffic"),
}


def main():
    S = pd.read_parquet(f"{VR}/red_proxy_sample.parquet")
    S["L0"] = S["sample"].map(lambda i: LAB[i][0]); S["L1"] = S["sample"].map(lambda i: LAB[i][1]); S["note"] = S["sample"].map(lambda i: LAB[i][2])
    S["labeller"] = "Claude (agent), blind to kind"; S.to_parquet(f"{VR}/red_proxy_labels.parquet", index=False)
    print(pd.crosstab(S.kind, S.L0, margins=True).to_string())


if __name__ == "__main__":
    main()
