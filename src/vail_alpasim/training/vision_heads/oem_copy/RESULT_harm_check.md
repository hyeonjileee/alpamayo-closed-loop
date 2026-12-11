# Harmonizer off vs on, gcol-only heads on 40 b1 scenes (/data/b1harm/off vs /data/b1harm/on), decision times
| group | set | near | fast vs slow (n) | approaching vs receding (n) | lead moving |
|---|---|---|---|---|---|
| rear | off | 0.986 | 0.837 (148) | 0.849 (238) | nan |
| rear | on | 0.985 | 0.893 (148) | 0.876 (238) | nan |
| front | off | 0.944 | 0.851 (180) | 0.875 (222) | 0.950 |
| front | on | 0.950 | 0.847 (180) | 0.902 (222) | 0.951 |

drops off - on: rear fast_slow -0.057, rear appr_rec -0.027, front fast_slow +0.005, front appr_rec -0.027
RULE: no drop > 0.05 -> harmonizer-off training only
