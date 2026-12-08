import json, glob
HS = {3: 6, 4: 14, 5: 12, 6: 26, 7: 24, 8: 36, 9: 48, 10: 60, 11: 70, 12: 84, 13: 94}   # Hardin–Sloane smallest known known
rows = []
for fn in sorted(glob.glob("certificates/t*.json")):
    r = json.load(open(fn))
    t, N = r["t"], r["points_in_design"]
    assert r["ok"] and r.get("hp_centre")
    rows.append((t, N, (t + 1) ** 2, "antipodal" if r["antipodal"] else "general",
                 r["box_radius"], r["rK_max"], r["dmin_certified_lower"], HS.get(t, "")))
print("| t | N (certified) | (t+1)² (previous rigorous size) | type | box radius | Krawczyk radius | min distance ≥ | Hardin–Sloane smallest known |")
print("|---|---|---|---|---|---|---|---|")
for t, N, F, ty, r, rk, d, hs in rows:
    print(f"| {t} | {N} | {F} | {ty} | {r:.1e} | {rk:.1e} | {d:.4f} | {hs} |")
