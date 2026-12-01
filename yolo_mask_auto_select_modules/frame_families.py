"""frame_families: ordnet die freigegebenen Donoren auch den Zellen ihrer FAMILIE zu.

Eingabe
  --families  families.json von ``group_sheet`` (gleicher sichtbarer Rahmen, Zuschnitt egal; je Familie die Zellen)
  --bank      Bank-Ordner mit frame_donor_members.json (von ``frame_donors approve``)

Jeder freigegebene Donor behaelt die Zellen seiner Gruppe und bekommt zusaetzlich alle Zellen der Familien, in denen
seine Gruppe liegt. Eine Zelle kann so mehrere Donoren haben (Donoren der Familie in anderen Zuschnitten); beim Einsetzen
(siblings.frame_donor_fill) waehlt jedes Tile den, dessen Silhouette und Farbe passen. Es wird nichts neu gerankt, die
bisherigen Auswahlen bleiben. Familien ohne freigegebenen Donor werden gemeldet: dort fehlt eine Auswahl im Ranker.

Das Original wird einmal als frame_donor_members.json.bak_families gesichert.
    python -m yolo_mask_auto_select_modules.frame_families --families F --bank B [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def assign(families_json: Path, bank: Path, dry_run: bool = False, units_json: Path | None = None,
           ranker_json: Path | None = None) -> dict:
    fams = json.loads(families_json.read_text(encoding="utf-8"))["families"]
    fm = bank / "frame_donor_members.json"
    if not fm.is_file():
        raise SystemExit(f"nicht gefunden: {fm} (erst 'frame_donors approve' ausfuehren)")
    don = json.loads(fm.read_text(encoding="utf-8"))
    orig = {lab: set(info.get("members", [])) for lab, info in don.items()}
    new = {lab: set(m) for lab, m in orig.items()}
    before = set().union(*orig.values()) if orig else set()
    no_donor, with_donor, cells_in_fams = [], 0, set()
    for f in fams:
        cells = set()
        for u in f["units"]:
            cells.update(u.get("members", []))
        cells_in_fams |= cells
        labs = [lab for lab, m in orig.items() if cells & m]
        if not labs:
            no_donor.append((len(cells), [u["label"] for u in f["units"]]))
            continue
        with_donor += 1
        for lab in labs:
            new[lab] |= cells
    after = set().union(*new.values()) if new else set()
    rep = {"families": len(fams), "families_with_donor": with_donor, "families_without_donor": no_donor,
           "cells_before": len(before), "cells_after": len(after), "cells_in_families": len(cells_in_fams),
           "donors": len(don), "memberships_before": sum(len(m) for m in orig.values()),
           "memberships_after": sum(len(m) for m in new.values())}
    print(f"Familien: {len(fams)} ({with_donor} mit freigegebenem Donor, {len(no_donor)} ohne)")
    print(f"Zellen mit mindestens einem Donor: {len(before)} -> {len(after)}  (Zellen in Familien: {len(cells_in_fams)})")
    print(f"Zuordnungen Donor-Zelle: {rep['memberships_before']} -> {rep['memberships_after']}  ({len(don)} Donoren)")
    for n, labs in sorted(no_donor, reverse=True)[:15]:
        print(f"   ohne Donor: {n} Zellen, Einheiten {', '.join(labs[:8])}{' ...' if len(labs) > 8 else ''}")
    if units_json is not None:
        units = json.loads(units_json.read_text(encoding="utf-8"))
        total = set().union(*[set(u["members"]) for u in units]) if units else set()
        unc = [(len(set(u["members"]) - after), u) for u in units if set(u["members"]) - after]
        n_unc = len(total - after)
        print(f"\nOHNE Donor nach der Zuordnung: {n_unc} von {len(total)} Zellen in {len(unc)} Einheiten")
        print("   (R = Gruppe war im Ranker, aber ohne Auswahl; G/E = nicht im Ranker, es gab kein brauchbares Ergebnis)")
        for n, u in sorted(unc, key=lambda q: -q[0])[:25]:
            kind = "im Ranker, nicht gewaehlt" if u["label"].startswith("R") else "nicht im Ranker"
            fam = f"Familie {u['family']}" if u["family"] >= 0 else "ohne Familie"
            print(f"   {u['label']:8s} {n:3d} Zellen  {u['cell_size'][0]}x{u['cell_size'][1]}  {u['colour']} s{u['shadow']:.0f}  {fam:14s} {kind}")
        rep["uncovered_cells"] = n_unc
    if ranker_json is not None:
        groups = json.loads(ranker_json.read_text(encoding="utf-8"))["groups"]
        need, covered_fam, prefilled = [], 0, 0
        for e in groups:
            cells = set(e["members"])
            frac = len(cells & after) / max(len(cells), 1)
            if e.get("prefill"):
                prefilled += 1
            elif frac >= 0.9:
                covered_fam += 1
            else:
                need.append((len(cells), e["id"], e["size"], frac, e.get("pool_total", 0)))
        print(f"\nRANKER ({len(groups)} Gruppen): {prefilled} vorgewaehlt (alte Auswahl), {covered_fam} ohne Auswahl, aber ueber ihre Familie "
              f"schon versorgt, {len(need)} muessen noch entschieden werden:")
        for n, gid, size, frac, pool in sorted(need, reverse=True)[:40]:
            print(f"   Gruppe {gid}: {n:3d} Zellen  {size[0]}x{size[1]}  davon schon versorgt {frac:.0%}  ({pool} Kandidaten)")
        rep["ranker_need_decision"] = [g[1] for g in need]
    if dry_run:
        print("Pruefung ohne Schreiben (--dry-run)")
        return rep
    bak = fm.with_name(fm.name + ".bak_families")
    if not bak.exists():
        shutil.copy2(fm, bak)
    for lab, info in don.items():
        info["members"] = sorted(new[lab])
        info["family_cells_added"] = len(new[lab] - orig[lab])
    fm.write_text(json.dumps(don, indent=1), encoding="utf-8")
    print(f"geschrieben: {fm}   (Sicherung: {bak})")
    return rep


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Donoren den Zellen ihrer Familie zuordnen")
    p.add_argument("--families", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--units", type=Path, default=None, help="units.json von group_sheet: meldet die Einheiten, die ohne Donor bleiben")
    p.add_argument("--ranker", type=Path, default=None,
                   help="donor_groups.json des Rankers: meldet die Gruppen, die noch eine Auswahl brauchen (nicht vorgewaehlt, nicht ueber die Familie versorgt)")
    a = p.parse_args(argv)
    assign(a.families.expanduser(), a.bank.expanduser(), a.dry_run, a.units.expanduser() if a.units else None,
           a.ranker.expanduser() if a.ranker else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
