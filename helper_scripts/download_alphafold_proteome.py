#!/usr/bin/env python3
"""Download and extract AlphaFold proteome archives.

Raw archives are saved to data/alphafold_proteins_raw/. Extracted PDB files
are written to data/alphafold_proteins/<species>/.

Examples:
    python helper_scripts/download_alphafold_proteome.py "E. coli"
    python helper_scripts/download_alphafold_proteome.py "E. coli" --extract-only
    python helper_scripts/download_alphafold_proteome.py "E. coli" --no-extract
    python helper_scripts/download_alphafold_proteome.py 83333
    python helper_scripts/download_alphafold_proteome.py --list
    python helper_scripts/download_alphafold_proteome.py --tax-id 4565
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "data" / "alphafold_proteins_raw"
DEFAULT_EXTRACT_DIR = ROOT / "data" / "alphafold_proteins"

METADATA_URL = "https://ftp.ebi.ac.uk/pub/databases/alphafold/download_metadata.json"
FTP_LATEST_URL = "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest"
GCS_BUCKET = "public-datasets-deepmind-alphafold-v4"
GCS_API_URL = f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o"
GCS_PUBLIC_URL = f"https://storage.googleapis.com/{GCS_BUCKET}"
USER_AGENT = "AI4DRUGS-AlphaFold-Downloader/1.0"


def request(url: str) -> Request:
    return Request(url, headers={"User-Agent": USER_AGENT})


def fetch_json(url: str) -> dict:
    with urlopen(request(url), timeout=120) as response:
        return json.load(response)


def normalise(value: object) -> str:
    text = str(value or "").lower()
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text).split())


def human_size(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} TB"


def load_proteomes() -> list[dict]:
    entries = fetch_json(METADATA_URL)
    return [entry for entry in entries if entry.get("type") == "proteome"]


def archive_tax_id(archive_name: str) -> str:
    parts = archive_name.split("_")
    return parts[1] if len(parts) > 1 and parts[1].isdigit() else ""


def resolve_proteome(query: str, proteomes: list[dict]) -> dict:
    wanted = normalise(query)

    def fields(entry: dict) -> list[str]:
        return [
            entry.get("species", ""),
            entry.get("common_name", ""),
            entry.get("reference_proteome", ""),
            entry.get("archive_name", ""),
            archive_tax_id(entry.get("archive_name", "")),
        ]

    exact = [entry for entry in proteomes if any(normalise(field) == wanted for field in fields(entry))]
    if exact:
        matches = exact
    else:
        matches = [entry for entry in proteomes if any(wanted in normalise(field) for field in fields(entry))]

    unique = {entry["archive_name"]: entry for entry in matches}
    matches = list(unique.values())

    if not matches:
        raise SystemExit(
            f"No AlphaFold v6 proteome matched '{query}'.\n"
            "Run with --list to see the 46 available proteomes, or use "
            "--tax-id <NCBI_TAX_ID> for other organisms."
        )
    if len(matches) > 1:
        print(f"'{query}' matched multiple proteomes:")
        print_proteomes(matches)
        raise SystemExit("Please use a more specific name, proteome ID, or taxonomy ID.")
    return matches[0]


def print_proteomes(proteomes: list[dict]) -> None:
    print(f"{'Reference proteome':<18} {'Species':<30} {'Common name':<28} {'Archive':<42} {'Size':>10}")
    print("-" * 132)
    for entry in sorted(proteomes, key=lambda item: item.get("species", "")):
        print(
            f"{entry.get('reference_proteome', ''):<18} "
            f"{entry.get('species', '')[:29]:<30} "
            f"{entry.get('common_name', '')[:27]:<28} "
            f"{entry.get('archive_name', '')[:41]:<42} "
            f"{human_size(entry.get('size_bytes', 0)):>10}"
        )


def download_file(url: str, destination: Path, expected_size: int | None = None, force: bool = False) -> Path:
    if destination.exists() and not force:
        if expected_size is None or destination.stat().st_size == expected_size:
            print(f"Already downloaded: {destination.name} ({human_size(destination.stat().st_size)})")
            return destination
        print(f"Existing file has an unexpected size, downloading again: {destination.name}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        partial.unlink()

    started = time.time()
    print(f"Downloading {destination.name} -> {destination.parent}")
    with urlopen(request(url), timeout=120) as response, partial.open("wb") as handle:
        total = expected_size or int(response.headers.get("Content-Length") or 0)
        done = 0
        last_report = 0.0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            done += len(chunk)
            now = time.time()
            if now - last_report >= 1.0 or (total and done >= total):
                percent = f" ({100 * done / total:.1f}%)" if total else ""
                print(f"\r  {human_size(done)}{percent}", end="", flush=True)
                last_report = now
    print()

    if expected_size is not None and partial.stat().st_size != expected_size:
        actual = partial.stat().st_size
        partial.unlink()
        raise SystemExit(f"Download incomplete: expected {expected_size} bytes, got {actual} bytes.")

    partial.replace(destination)
    print(f"Saved {destination} ({human_size(destination.stat().st_size)}, {time.time() - started:.1f}s)")
    return destination


def download_v6_proteome(entry: dict, out_dir: Path, force: bool) -> list[Path]:
    archive = entry["archive_name"]
    url = f"{FTP_LATEST_URL}/{quote(archive)}"
    path = download_file(url, out_dir / archive, entry.get("size_bytes"), force)
    return [path]


def list_gcs_tax_id_shards(tax_id: str) -> list[dict]:
    params = {
        "prefix": f"proteomes/proteome-tax_id-{tax_id}-",
        "fields": "items(name,size),nextPageToken",
        "maxResults": "1000",
    }
    items: list[dict] = []
    page_token = None
    while True:
        if page_token:
            params["pageToken"] = page_token
        data = fetch_json(f"{GCS_API_URL}?{urlencode(params)}")
        items.extend(data.get("items", []))
        page_token = data.get("nextPageToken")
        if not page_token:
            break

    shards = [item for item in items if item["name"].endswith("_v4.tar")]
    if not shards:
        raise SystemExit(
            f"No AlphaFold v4 shards found for taxonomy ID {tax_id} in the public GCS bucket.\n"
            "Check the NCBI taxonomy ID, or download individual v6 PDBs via "
            "https://alphafold.ebi.ac.uk/files/AF-<UNIPROT>-F1-model_v6.pdb"
        )
    return shards


def download_gcs_tax_id(tax_id: str, out_dir: Path, force: bool) -> list[Path]:
    shards = list_gcs_tax_id_shards(tax_id)

    def shard_number(item: dict) -> int:
        try:
            return int(Path(item["name"]).name.split("-")[-1].split("_")[0])
        except ValueError:
            return 0

    paths = []
    for item in sorted(shards, key=shard_number):
        name = Path(item["name"]).name
        url = f"{GCS_PUBLIC_URL}/{quote(item['name'], safe='/')}"
        paths.append(download_file(url, out_dir / name, int(item["size"]), force))
    return paths


def slugify(value: str) -> str:
    return "_".join(re.findall(r"[A-Za-z0-9]+", value)) or "unknown"


def species_subfolder(entry: dict, fallback: str) -> str:
    return entry.get("species") or entry.get("common_name") or entry.get("reference_proteome") or fallback


def extract_archive(
    archive: Path,
    extract_root: Path,
    species: str,
    keep_gz: bool = False,
    include_cif: bool = False,
    force: bool = False,
) -> Path:
    destination = extract_root / slugify(species)
    destination.mkdir(parents=True, exist_ok=True)

    suffixes = (".pdb", ".pdb.gz")
    if include_cif:
        suffixes += (".cif", ".cif.gz")

    extracted = 0
    skipped = 0
    print(f"Extracting {archive.name} -> {destination}")

    with tarfile.open(archive, mode="r:*") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(suffixes):
                continue

            output_name = Path(member.name).name
            if not keep_gz and output_name.endswith(".gz"):
                output_name = output_name[:-3]

            output = destination / output_name
            if output.exists() and not force:
                skipped += 1
                continue

            source = tar.extractfile(member)
            if source is None:
                continue

            partial = output.with_name(output.name + ".part")
            with source:
                if not keep_gz and member.name.endswith(".gz"):
                    with gzip.open(source, "rb") as compressed, partial.open("wb") as handle:
                        shutil.copyfileobj(compressed, handle, length=1024 * 1024)
                else:
                    with partial.open("wb") as handle:
                        shutil.copyfileobj(source, handle, length=1024 * 1024)
            partial.replace(output)

            extracted += 1
            if extracted % 500 == 0:
                print(f"\r  extracted {extracted} file(s)...", end="", flush=True)

    print()
    if extracted or skipped:
        message = f"Extracted {extracted} file(s) to {destination}"
        if skipped:
            message += f" ({skipped} already present)"
        print(message)
    else:
        print(f"Warning: no PDB/CIF files found in {archive.name}")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and extract AlphaFold proteome archives.",
    )
    parser.add_argument("organism", nargs="?", help='Organism name, taxonomy ID, proteome ID, or archive name (e.g. "E. coli").')
    parser.add_argument("--tax-id", help="NCBI taxonomy ID for organisms outside the 46 AlphaFold v6 proteomes (downloads v4 GCS shards).")
    parser.add_argument("--list", action="store_true", help="List the available AlphaFold v6 proteomes and exit.")
    parser.add_argument("--force", action="store_true", help="Download again and overwrite existing extracted files.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help=f"Raw archive directory (default: {DEFAULT_OUT_DIR}).")
    parser.add_argument("--extract-dir", type=Path, default=DEFAULT_EXTRACT_DIR, help=f"Extraction root (default: {DEFAULT_EXTRACT_DIR}).")
    parser.add_argument("--no-extract", action="store_true", help="Download only; do not extract.")
    parser.add_argument("--extract-only", action="store_true", help="Extract an existing archive without downloading.")
    parser.add_argument("--keep-gz", action="store_true", help="Keep .pdb.gz/.cif.gz files compressed instead of decompressing them.")
    parser.add_argument("--include-cif", action="store_true", help="Also extract mmCIF files (PDB files are extracted by default).")
    args = parser.parse_args()

    if args.extract_only and args.no_extract:
        parser.error("--extract-only cannot be combined with --no-extract")

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = args.extract_dir.expanduser().resolve()
    extract_dir.mkdir(parents=True, exist_ok=True)

    if args.list:
        print_proteomes(load_proteomes())
        return 0

    extraction_jobs: list[tuple[Path, str]] = []

    if args.tax_id:
        species = f"tax_id_{args.tax_id}"
        if args.extract_only:
            paths = sorted(out_dir.glob(f"proteome-tax_id-{args.tax_id}-*_v4.tar"))
            if not paths:
                raise SystemExit(
                    f"No existing archive for taxonomy ID {args.tax_id} in {out_dir}. "
                    "Run without --extract-only to download it first."
                )
        else:
            paths = download_gcs_tax_id(args.tax_id, out_dir, args.force)
        extraction_jobs = [(path, species) for path in paths]
    else:
        if not args.organism:
            parser.print_help()
            return 2
        entry = resolve_proteome(args.organism, load_proteomes())
        species = species_subfolder(entry, args.organism)
        archive = out_dir / entry["archive_name"]
        print(
            f"Selected: {entry.get('species')} ({entry.get('common_name')}), "
            f"{entry.get('reference_proteome')}, {entry.get('num_predicted_structures')} models, "
            f"{human_size(entry.get('size_bytes', 0))}"
        )
        if args.extract_only:
            if not archive.exists():
                raise SystemExit(f"Archive not found: {archive}. Run without --extract-only to download it first.")
            paths = [archive]
        else:
            paths = download_v6_proteome(entry, out_dir, args.force)
        extraction_jobs = [(path, species) for path in paths]

    if not args.no_extract:
        for path, species in extraction_jobs:
            extract_archive(path, extract_dir, species, args.keep_gz, args.include_cif, args.force)

    print(f"\nDone. {len(paths)} archive(s) in {out_dir}")
    for path in paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (HTTPError, URLError) as error:
        print(f"Download failed: {error}", file=sys.stderr)
        raise SystemExit(1)
