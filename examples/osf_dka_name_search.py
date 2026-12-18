"""Searches the OSF tables and glucose exports for a patient name.

Run on NCSA Nightingale only. Interactive mode PRINTS NAMES, MRNs AND BIRTH
DATES: read them on the cluster and never copy them off it. ``--audit`` prints
counts only.

Interactive::

    python examples/osf_dka_name_search.py \\
        --osf-root /projects/<group>/RITM0187468_DKA_CSV \\
        --dexcom-dir /projects/<group>/unscrubbed_dexom \\
        --glooko-root /projects/<group>/Glooko

    search> doe jane      words in any order; case and punctuation ignored
    search> raw doe jane  also scan every line of every OSF file (slow)
    search> q             quit

Names are typed at the prompt, not on the command line, so they don't end up
in your shell history.

Counts for every entry in patient_map_review.csv::

    python examples/osf_dka_name_search.py --osf-root ... --dexcom-dir ... \\
        --glooko-root ... --audit
"""

import argparse

from pyhealth.datasets.osf_dka_name_search import NameSearch, audit_review


def _print_results(search: NameSearch, query: str, limit: int) -> None:
    raw = query.lower().startswith("raw ")
    if raw:
        query = query[4:]
    found = search.search(query)
    print(f"OSF tables: {len(found['osf'])} name records")
    for name, mrn, dob, where in found["osf"][:limit]:
        more = f" (+{len(where) - 3} more)" if len(where) > 3 else ""
        print(f"  {name} | MRN {mrn or '-'} | born {dob or '-'} | {', '.join(where[:3])}{more}")
    print(f"Dexcom files: {len(found['dexcom'])}")
    for name, dob, link in found["dexcom"][:limit]:
        print(f"  {name} | born {dob or '-'} | {link or 'no patient map yet'}")
    print(f"Glooko folders: {len(found['glooko'])}")
    for name, n, first, last, link in found["glooko"][:limit]:
        print(f"  {name} | {n} intervals, {first} .. {last} | {link or 'no patient map yet'}")
    if raw:
        total, lines = search.raw_search(query, limit)
        print(f"Raw lines in OSF files: {total}")
        for where, number, text in lines:
            print(f"  {where}:{number}: {text}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--osf-root", required=True, help="Directory of the OSF tables (searched at any depth).")
    parser.add_argument("--dexcom-dir", help="Directory of Clarity_Export_*.csv files.")
    parser.add_argument("--glooko-root", help="Directory holding the 'First Last' folders.")
    parser.add_argument("--out-dir", help="Directory of patient_map.csv. Default: <osf-root>/glucose.")
    parser.add_argument("--limit", type=int, default=25, help="Most results shown per source.")
    parser.add_argument("--audit", action="store_true",
                        help="Count, for each review entry, whether the name exists in OSF. Counts only.")
    args = parser.parse_args()

    print("Indexing...", flush=True)
    search = NameSearch(args.osf_root, args.dexcom_dir, args.glooko_root, args.out_dir)
    print(f"{len(search.osf_files)} OSF files ({len(search.osf_files) - len(search.files_without_names)} "
          f"with name columns), {len(search.dexcom_files)} Dexcom files, "
          f"{len(search.glooko_folders)} Glooko folders")

    if args.audit:
        for key, value in audit_review(search, args.out_dir).items():
            print(f"  {key}: {value}")
        return

    print("This prints names. Keep the output on the cluster. Type q to quit.")
    while True:
        try:
            query = input("search> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if query.lower() in {"q", "quit", "exit"}:
            break
        if query:
            _print_results(search, query, args.limit)


if __name__ == "__main__":
    main()
