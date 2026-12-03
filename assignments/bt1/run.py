"""BT1 entry point; the recognition pipeline has not been implemented yet."""

from pipeline import STATUS, TASK_ID


def main() -> int:
    print(f"{TASK_ID}: scaffold ready; pipeline status={STATUS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
