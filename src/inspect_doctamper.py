
from pathlib import Path
import lmdb

DATASET_ROOT = Path(r"D:\Mini Project\dataset")

DATABASES = [
    "DocTamperV1-FCD",
    "DocTamperV1-SCD",
    "DocTamperV1-TrainingSet",
    "DocTamperV1-TestingSet",
]


def inspect_database(folder_name):
    folder = DATASET_ROOT / folder_name
    db_path = folder / "data.mdb"

    print(f"\n{'=' * 60}")
    print(f"Dataset: {folder_name}")
    print(f"Database exists: {db_path.exists()}")

    if not db_path.exists():
        print("ERROR: data.mdb was not found.")
        return

    try:
        env = lmdb.open(
            str(folder),
            readonly=True,
            lock=False,
            readahead=False,
            max_readers=1,
        )

        with env.begin() as txn:
            cursor = txn.cursor()
            count = 0

            for key, value in cursor:
                if count < 8:
                    print(
                        f"Key: {key[:100]!r} | "
                        f"Value size: {len(value)} bytes"
                    )
                count += 1

            print(f"Total database entries: {count}")

        env.close()

    except Exception as exc:
        print(f"Could not inspect database: {exc}")


def main():
    for name in DATABASES:
        inspect_database(name)


if __name__ == "__main__":
    main()
