"""Prepares the OSF DKA data: links glucose exports, flattens them, writes the config.

Runs on NCSA Nightingale. Prints counts, column names and date formats only.
Names stay in the review files written next to the outputs, which you check
on the cluster. ``OSFDKADataset`` runs the same steps itself when they are
missing or stale; this script redoes them all and shows what happened.

Example::

    python examples/osf_dka_prepare_glucose.py \\
        --osf-root /projects/<group>/RITM0187468_DKA_CSV \\
        --dexcom-dir /projects/<group>/unscrubbed_dexom \\
        --glooko-root /projects/<group> \\
        --reference-map /path/to/old_pat_name_id.csv

Then load any tables with
``OSFDKADataset(root=<osf-root>, tables=[..., "dexcom_events", "glooko_cgm"], ...)``.
"""

import argparse

from pyhealth.datasets.osf_dka_config import prepare_osf_dka, write_osf_config
from pyhealth.datasets.osf_dka_glucose import (
    build_patient_map,
    check_glooko_times,
    diagnose_sources,
)


def print_tables(tables: dict) -> None:
    """Prints each table's event time and how its date columns parse."""
    for name, entry in tables.items():
        if "skipped" in entry:
            print(f"  {name}: skipped ({entry['skipped']})")
            continue
        print(f"  {name}: event time {entry['event_time']}")
        for column, stats in entry.get("date_columns", {}).items():
            formats = ", ".join(f"{fmt} x{n}" for fmt, n in stats["formats"].items()) or "none"
            print(f"    {column}: {stats['non_blank']} non-blank, {stats['unparsed']} unparsed; "
                  f"formats: {formats}")
            for shape, n in stats["unparsed_shapes"]:
                print(f"      unparsed shape {shape!r}: {n}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--osf-root", required=True, help="Directory of the OSF CSV tables.")
    parser.add_argument("--dexcom-dir", help="Directory of Clarity_Export_*.csv files.")
    parser.add_argument("--glooko-root", help="Directory holding the 'First Last' folders.")
    parser.add_argument("--out-dir", help="Output directory. Default: <osf-root>/glucose.")
    parser.add_argument("--reference-map", help="Earlier name-to-MRN CSV to compare with.")
    parser.add_argument("--map-only", action="store_true", help="Build the patient map only.")
    parser.add_argument(
        "--config-only",
        action="store_true",
        help="Rewrite the dataset config from the CSV headers and report date formats, then stop.",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Report name shapes and partial-match counts, then stop. Prints no names.",
    )
    parser.add_argument(
        "--check-times",
        action="store_true",
        help="Check that Glooko time columns parse as YYYY-MM-DD HH:MM, then stop.",
    )
    args = parser.parse_args()

    if args.check_times:
        for kind, entry in check_glooko_times(args.glooko_root).items():
            print(f"{kind}: {entry['files']} files ({entry['files_empty']} empty, "
                  f"{entry['files_failed']} unreadable), {entry['rows']} rows, "
                  f"time column used: {entry['chosen_column']}")
            for column, stats in entry["columns"].items():
                print(f"  {column}: in {stats['files_with_column']} files, "
                      f"{stats['parsed']} parsed ({stats['parsed_fallback']} by fallback format), "
                      f"{stats['blank']} blank, {stats['bad']} bad "
                      f"(in {stats['files_with_bad']} files)")
                for shape, n in stats["bad_shapes"]:
                    print(f"    unparsed shape {shape!r}: {n}")
        return

    if args.diagnose:
        report = diagnose_sources(args.osf_root, args.dexcom_dir, args.glooko_root)
        for key, value in report.items():
            if isinstance(value, list):
                print(f"  {key}:")
                for item in value:
                    print(f"    {item}")
            else:
                print(f"  {key}: {value}")
        return

    out_dir = args.out_dir or f"{args.osf_root.rstrip('/')}/glucose"
    if args.config_only:
        report = write_osf_config(args.osf_root, out_dir)
        print("Tables:")
        print_tables(report["tables"])
        print(f"Config: {report['config']}")
        return
    if args.map_only or args.reference_map:
        print("Patient map:")
        counts = build_patient_map(
            args.osf_root, args.dexcom_dir, args.glooko_root, out_dir, args.reference_map
        )
        for key, value in counts.items():
            print(f"  {key}: {value}")
        if args.map_only:
            return

    result = prepare_osf_dka(
        args.osf_root, args.dexcom_dir, args.glooko_root, out_dir,
        rebuild=not args.reference_map,  # the map was just built above
    )
    if "map" in result:
        print("Patient map:")
        for key, value in result["map"].items():
            print(f"  {key}: {value}")
    if "glucose" in result:
        print("Glucose tables:")
        for key, value in sorted(result["glucose"].items()):
            print(f"  {key}: {value}")
    if "tables" in result:
        print("Tables:")
        print_tables(result["tables"])
    print(f"Config: {result['config']}")


if __name__ == "__main__":
    main()
